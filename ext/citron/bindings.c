#include "bindings.h"
#include <ruby/thread.h>
#include "weights.h"
#include <string.h>
#include <errno.h>
#include <unistd.h>
#include <stdlib.h>
#ifdef __GLIBC__
#include <malloc.h>
#endif

typedef struct {
    VALUE owner;
    void *address;
    size_t size, offset;
    int view, mapped_file;
} Buffer;

static VALUE buffer_class;

static void release(Buffer *b) {
    if (b->address && b->mapped_file) citron_unmap_weights(b->address, b->size);
    b->address = NULL;
}

static void mark_buffer(void *ptr) { rb_gc_mark(((Buffer *)ptr)->owner); }
static void free_buffer(void *ptr) { release(ptr); xfree(ptr); }

static const rb_data_type_t buffer_type = {
    "Citron::Buffer", {mark_buffer, free_buffer}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static Buffer *get_buffer(VALUE value) {
    Buffer *b;
    TypedData_Get_Struct(value, Buffer, &buffer_type, b);
    return b;
}

VALUE citron_buffer(void *address, size_t size, VALUE owner, int mapped_file) {
    Buffer *b;
    VALUE result = TypedData_Make_Struct(buffer_class, Buffer, &buffer_type, b);
    *b = (Buffer){.address = address, .size = size, .owner = owner, .mapped_file = mapped_file};
    return result;
}

void citron_buffer_close(VALUE value) {
    Buffer *b = get_buffer(value);
    if (b->view) rb_raise(rb_eArgError, "expected a whole mapping");
    release(b);
}

static void check_range(size_t capacity, size_t offset, size_t size) {
    if (offset > capacity || size > capacity - offset)
        rb_raise(rb_eRangeError, "access outside buffer");
}

static void *address(VALUE value, size_t offset, size_t size, int write) {
    Buffer *b = get_buffer(value);
    check_range(b->size, offset, size);
    Buffer *root = b->view ? get_buffer(b->owner) : b;
    if (!root->address) rb_raise(rb_eIOError, "buffer is closed");
    if (write && root->mapped_file) rb_raise(rb_eIOError, "model mapping is read-only");
    return (char *)root->address + b->offset + offset;
}

const void *citron_buffer_input(VALUE value, size_t size) {
    if (RB_TYPE_P(value, T_STRING)) {
        check_range(RSTRING_LEN(value), 0, size);
        return RSTRING_PTR(value);
    }
    return address(value, 0, size, 0);
}

void *citron_buffer_output(VALUE value, size_t size) {
    if (RB_TYPE_P(value, T_STRING)) {
        check_range(RSTRING_LEN(value), 0, size);
        rb_str_modify(value);
        return RSTRING_PTR(value);
    }
    return address(value, 0, size, 1);
}

VALUE citron_buffer_slice(VALUE self, size_t offset, size_t length) {
    Buffer *b = get_buffer(self);
    check_range(b->size, offset, length);
    Buffer *view;
    VALUE result = TypedData_Make_Struct(buffer_class, Buffer, &buffer_type, view);
    *view = (Buffer){.owner = b->view ? b->owner : self, .view = 1,
                     .offset = b->offset + offset, .size = length};
    return result;
}

static VALUE buffer_add(VALUE self, VALUE delta) {
    size_t size = get_buffer(self)->size, offset = NUM2SIZET(delta);
    check_range(size, offset, 0);
    return citron_buffer_slice(self, offset, size - offset);
}

static VALUE buffer_read(VALUE self, VALUE offset, VALUE length) {
    long n = NUM2LONG(length);
    if (n < 0) rb_raise(rb_eRangeError, "negative length");
    return rb_str_new(address(self, NUM2SIZET(offset), n, 0), n);
}

static VALUE buffer_write(VALUE self, VALUE offset, VALUE length, VALUE input) {
    size_t n = NUM2SIZET(length);
    const void *src = citron_buffer_input(input, n);
    memmove(address(self, NUM2SIZET(offset), n, 1), src, n);
    return input;
}

// Copy into an existing string, so that a recycled one is reused rather
// than a fresh allocation faulted in page by page.
static VALUE buffer_read_into(VALUE self, VALUE offset, VALUE output) {
    Check_Type(output, T_STRING);
    long n = RSTRING_LEN(output);
    const void *src = address(self, NUM2SIZET(offset), n, 0);
    rb_str_modify(output);
    memcpy(RSTRING_PTR(output), src, n);
    return output;
}

// Both Metal's shared arena and Vulkan's mapped staging buffer are CPU accessible.
void citron_transfer_file(int fd, int64_t pos, char *p, size_t left, int restore) {
    if (pos < 0 || left > (size_t)(INT64_MAX - pos))
        rb_raise(rb_eRangeError, "invalid session file range");
    while (left) {
        size_t size = left < (8 << 20) ? left : (8 << 20);
        ssize_t n = restore ? pread(fd, p, size, pos) : pwrite(fd, p, size, pos);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            rb_sys_fail("transferring session KV");
        if (!n)
            rb_raise(rb_eIOError, "short session KV transfer");
        pos += n;
        p += n;
        left -= n;
    }
}

#ifdef __GLIBC__
static void *trim_without_gvl(void *unused) {
    (void)unused;
    return (void *)(intptr_t)malloc_trim(0);
}
#endif

// Give the heap pages that free() kept back to the system. True if any were.
static VALUE memory_trim(VALUE self) {
#ifdef __GLIBC__
    return rb_thread_call_without_gvl(trim_without_gvl, NULL, NULL, NULL) ? Qtrue : Qfalse;
#else
    return Qfalse;
#endif
}

// The prompt cache holds many strings of 1 to 100 MB (KV rows, recurrent
// states) that come and go on several threads. With glibc's defaults each
// thread grows arenas of its own, and pieces under the dynamic mmap
// threshold (up to 32 MB) are carved from them; freeing them leaves holes
// the process keeps, so its memory grew far past what the cache held.
// A fixed 8 MB threshold gives the large strings (KV rows) mappings of
// their own, returned to the system on free, while the many ~1 MB state
// pieces stay in the heap: a mapping each could reach vm.max_map_count.
// Memory.trim returns the heap's free pages. A few arenas are enough for
// the threads that allocate. The MALLOC_ARENA_MAX and
// MALLOC_MMAP_THRESHOLD_ environment variables still win.
static void tune_malloc(void) {
#ifdef __GLIBC__
    if (!getenv("MALLOC_MMAP_THRESHOLD_")) mallopt(M_MMAP_THRESHOLD, 8 << 20);
    if (!getenv("MALLOC_ARENA_MAX")) mallopt(M_ARENA_MAX, 4);
#endif
}

void Init_citron_native(void) {
    VALUE citron = rb_define_module("Citron");
    tune_malloc();
    VALUE memory = rb_define_module_under(citron, "Memory");
    rb_define_singleton_method(memory, "trim", memory_trim, 0);
    buffer_class = rb_define_class_under(citron, "Buffer", rb_cObject);
    rb_undef_alloc_func(buffer_class);
    rb_define_method(buffer_class, "+", buffer_add, 1);
    rb_define_method(buffer_class, "[]", buffer_read, 2);
    rb_define_method(buffer_class, "[]=", buffer_write, 3);
    rb_define_method(buffer_class, "read_into", buffer_read_into, 2);
    citron_init_compute(citron);
    citron_init_weights(citron);
    citron_init_vocab(citron);
    citron_init_vision(citron);
}
