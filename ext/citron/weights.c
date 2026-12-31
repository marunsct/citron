#include "bindings.h"
#include "weights.h"
#include "ggml-quants.h"
#include <ruby/thread.h>

static enum ggml_type weight_type(VALUE value) {
    int type = NUM2INT(value);
    if (type < 0 || type >= GGML_TYPE_COUNT || !ggml_get_type_traits(type)->blck_size)
        rb_raise(rb_eArgError, "invalid GGML type");
    return type;
}

static size_t row_bytes(enum ggml_type type, int64_t cols) {
    if (cols <= 0 || cols % ggml_blck_size(type))
        rb_raise(rb_eArgError, "invalid number of columns for weight type");
    return ggml_row_size(type, cols);
}

static size_t product(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) rb_raise(rb_eRangeError, "tensor size overflow");
    return a * b;
}

static VALUE row_size(VALUE self, VALUE type, VALUE cols) {
    return SIZET2NUM(row_bytes(weight_type(type), NUM2INT(cols)));
}

static VALUE dequantize(VALUE self, VALUE format, VALUE src, VALUE dest, VALUE count) {
    enum ggml_type type = weight_type(format);
    int n = NUM2INT(count);
    const void *data = citron_buffer_input(src, row_bytes(type, n));
    float *out = citron_buffer_output(dest, (size_t)n * sizeof(float));
    ggml_to_float_t decode = ggml_get_type_traits(type)->to_float;
    if (type == GGML_TYPE_F32) memcpy(out, data, n * sizeof(float));
    else if (type == GGML_TYPE_Q8_K) dequantize_row_q8_K(data, out, n);
    else if (decode) decode(data, out, n);
    else rb_raise(rb_eArgError, "unsupported dequantization");
    return Qnil;
}

static VALUE fp16_row(VALUE self, VALUE src, VALUE dest, VALUE count) {
    unsigned n = NUM2UINT(count);
    ggml_fp32_to_fp16_row(citron_buffer_input(src, sizeof(float) * n),
                          citron_buffer_output(dest, sizeof(ggml_fp16_t) * n), n);
    return Qnil;
}

static VALUE bf16_planes(VALUE self, VALUE src, VALUE dest, VALUE count) {
    unsigned n = NUM2UINT(count);
    if (n % 1024) rb_raise(rb_eArgError, "incomplete BF16 tile");
    citron_bf16_planes(citron_buffer_input(src, sizeof(ggml_bf16_t) * n),
                   citron_buffer_output(dest, sizeof(ggml_fp16_t) * n), n);
    return Qnil;
}

static VALUE compact(VALUE self, VALUE format, VALUE input, VALUE output, VALUE cols, VALUE rows) {
    enum ggml_type type = weight_type(format);
    int c = NUM2INT(cols), r = NUM2INT(rows);
    if (r < 0 || c <= 0 || c % 256 || r % 4)
        rb_raise(rb_eArgError, "invalid tile dimensions");
    size_t bytes = product(row_bytes(type, c), r);
    const void *src = citron_buffer_input(input, bytes);
    return INT2NUM(citron_compact_tiles(type, src, citron_buffer_output(output, bytes), c, r));
}

static VALUE map(VALUE self, VALUE fd, VALUE size) {
    size_t bytes = NUM2SIZET(size);
    void *p = citron_map_weights(NUM2INT(fd), bytes);
    if (!p) rb_sys_fail("mmap");
    return citron_buffer(p, bytes, Qnil, 1);
}

static VALUE unmap(VALUE self, VALUE mapping) {
    citron_buffer_close(mapping);
    return Qnil;
}

typedef struct Gather {
    const void *src;
    const uint32_t *ids;
    float *out;
    int type, cols, count, copies, prefetch, status;
    unsigned rows;
} Gather;

static void *gather_without_gvl(void *ptr) {
    Gather *g = ptr;
    g->status = citron_gather_rows(g->src, g->type, g->cols, g->rows, g->ids, g->count, g->copies, g->out, g->prefetch);
    return NULL;
}

// Rows come from a file mapping and may fault in from disk (the n-gram table
// is larger than RAM), so a prompt chunk's gather lets other threads, such as
// another GPU's, keep running. A decode step's few rows keep the GVL: giving
// it up and taking it back costs more than they do (about 2.5% of decode).
// The arguments stay referenced on this stack frame, so GC cannot free them.
#define GATHER_WITHOUT_GVL_ROWS 64
static VALUE gather(VALUE self, VALUE mapping, VALUE format, VALUE cols, VALUE rows,
                    VALUE ids, VALUE count, VALUE copies, VALUE dest, VALUE prefetch) {
    enum ggml_type type = weight_type(format);
    int c = NUM2INT(cols), n = NUM2INT(count), repeat = NUM2INT(copies);
    unsigned r = NUM2UINT(rows);
    if (n < 0 || repeat < 1) rb_raise(rb_eArgError, "invalid gather dimensions");
    size_t bytes = product(product((size_t)c * sizeof(float), repeat), n);
    Gather g = {.src = citron_buffer_input(mapping, product(row_bytes(type, c), r)),
                .ids = citron_buffer_input(ids, n * sizeof(uint32_t)), .out = citron_buffer_output(dest, bytes),
                .type = type, .cols = c, .count = n, .copies = repeat, .prefetch = NUM2INT(prefetch), .rows = r};
    if (n >= GATHER_WITHOUT_GVL_ROWS) rb_thread_call_without_gvl(gather_without_gvl, &g, NULL, NULL);
    else gather_without_gvl(&g);
    RB_GC_GUARD(mapping);
    RB_GC_GUARD(ids);
    RB_GC_GUARD(dest);
    return INT2NUM(g.status);
}

static VALUE ple_rows(VALUE self, VALUE ids, VALUE count, VALUE history, VALUE depth,
                      VALUE multipliers, VALUE offsets, VALUE sizes, VALUE per_gram,
                      VALUE eos, VALUE rows) {
    unsigned n = NUM2UINT(count), d = NUM2UINT(depth), per = NUM2UINT(per_gram);
    if (d == 0) rb_raise(rb_eArgError, "empty n-gram history");
    size_t bytes = product((size_t)d * per, sizeof(uint32_t));
    /* Read from the model file; every row index is taken modulo one of them. */
    const uint32_t *table_sizes = citron_buffer_input(sizes, bytes);
    for (size_t i = 0; i < (size_t)d * per; ++i)
        if (!table_sizes[i]) rb_raise(rb_eArgError, "empty n-gram table");
    citron_ple_rows(citron_buffer_input(ids, n * sizeof(uint32_t)), n,
                citron_buffer_output(history, d * sizeof(uint32_t)), d,
                citron_buffer_input(multipliers, ((size_t)d + 1) * sizeof(uint64_t)),
                citron_buffer_input(offsets, bytes), table_sizes, per, NUM2UINT(eos),
                citron_buffer_output(rows, product(bytes, n)));
    return Qnil;
}

void citron_init_weights(VALUE citron) {
    VALUE mod = rb_define_module_under(citron, "Weights");
    rb_define_singleton_method(mod, "ggml_row_size", row_size, 2);
    rb_define_singleton_method(mod, "dequantize", dequantize, 4);
    rb_define_singleton_method(mod, "ggml_fp32_to_fp16_row", fp16_row, 3);
    rb_define_singleton_method(mod, "bf16_planes", bf16_planes, 3);
    rb_define_singleton_method(mod, "compact_tiles", compact, 5);
    rb_define_singleton_method(mod, "map_weights", map, 2);
    rb_define_singleton_method(mod, "unmap_weights", unmap, 1);
    rb_define_singleton_method(mod, "gather_rows", gather, 9);
    rb_define_singleton_method(mod, "ple_rows", ple_rows, 10);
}
