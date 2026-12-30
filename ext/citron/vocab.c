#include "bindings.h"
#undef DEPRECATED
#include "llama.h"
#include <ruby/thread.h>

static VALUE vocab_class;
/* Tokenizing runs without the GVL: a close meanwhile leaves the model to the
 * last user. */
typedef struct Vocabulary {
    struct llama_model *model, *closing;
    unsigned users;
} Vocabulary;
static void free_model(void *ptr) {
    Vocabulary *v = ptr;
    if (v->model) llama_model_free(v->model);
    if (v->closing) llama_model_free(v->closing);
    xfree(ptr);
}
static const rb_data_type_t model_type = {
    "Citron::Vocab::Model", {NULL, free_model}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static Vocabulary *handle(VALUE value) {
    Vocabulary *ptr;
    TypedData_Get_Struct(value, Vocabulary, &model_type, ptr);
    return ptr;
}

const struct llama_model *citron_vocab_model(VALUE value) {
    struct llama_model *model = handle(value)->model;
    if (!model) rb_raise(rb_eIOError, "vocabulary is closed");
    return model;
}

static const struct llama_vocab *vocabulary(VALUE value) {
    struct llama_model *model = handle(value)->model;
    if (!model) rb_raise(rb_eIOError, "vocabulary is closed");
    return llama_model_get_vocab(model);
}

static VALUE vocab_open(VALUE self, VALUE path) {
    struct llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    Vocabulary *v;
    VALUE result = TypedData_Make_Struct(vocab_class, Vocabulary, &model_type, v);
    v->model = llama_model_load_from_file(StringValueCStr(path), params);
    if (!v->model) rb_raise(rb_eIOError, "could not open vocabulary");
    return result;
}

static VALUE vocab_close(VALUE self, VALUE value) {
    Vocabulary *v = handle(value);
    if (v->users) {
        if (v->model) v->closing = v->model;
    } else if (v->model) {
        llama_model_free(v->model);
    }
    v->model = NULL;
    return Qnil;
}

/* A long prompt takes a good part of a second, during which the threads that
 * feed the GPUs must go on: tokenize a private copy of the text without the
 * GVL, once, growing the output if the first guess was short. The vocabulary
 * is read only, so threads may tokenize at the same time. */
typedef struct Tokenize {
    Vocabulary *owner;
    const struct llama_vocab *vocab;
    char *text;
    int32_t length, capacity, n;
    llama_token *ids;
    bool add_special, parse_special;
} Tokenize;

static void *tokenize_without_gvl(void *ptr) {
    Tokenize *t = ptr;
    t->n = llama_tokenize(t->vocab, t->text, t->length, t->ids, t->capacity, t->add_special, t->parse_special);
    return NULL;
}

static VALUE tokenize_body(VALUE ptr) {
    Tokenize *t = (Tokenize *)ptr;
    for (int attempt = 0; attempt < 2; ++attempt) {
        t->ids = ruby_xrealloc2(t->ids, t->capacity, sizeof(*t->ids));
        rb_thread_call_without_gvl(tokenize_without_gvl, t, NULL, NULL);
        if (t->n >= 0) break;
        t->capacity = -t->n;
    }
    if (t->n < 0) rb_raise(rb_eRuntimeError, "tokenization failed");
    VALUE result = rb_ary_new_capa(t->n);
    for (int32_t i = 0; i < t->n; ++i) rb_ary_push(result, INT2NUM(t->ids[i]));
    return result;
}

static VALUE tokenize_free(VALUE ptr) {
    Tokenize *t = (Tokenize *)ptr;
    if (!--t->owner->users && t->owner->closing) {
        llama_model_free(t->owner->closing);
        t->owner->closing = NULL;
    }
    xfree(t->text);
    xfree(t->ids);
    return Qnil;
}

/* Vocab.tokens(model, text, parse_special = true, add_special = true): with
 * parse_special false, the text of control tokens is tokenized as ordinary text. */
static VALUE tokens(int argc, VALUE *argv, VALUE self) {
    VALUE model, text, parse, add;
    rb_scan_args(argc, argv, "22", &model, &text, &parse, &add);
    bool parse_special = NIL_P(parse) || RTEST(parse), add_special = NIL_P(add) || RTEST(add);
    /* First: converting text may run Ruby code, which may close the model. */
    StringValue(text);
    const struct llama_vocab *v = vocabulary(model);
    long length = RSTRING_LEN(text);
    if (length > INT32_MAX) rb_raise(rb_eRangeError, "prompt too long");
    if (length == 0 && !add_special) return rb_ary_new();
    /* A token is at least one byte; two more for the added specials. */
    Tokenize t = {.owner = handle(model), .vocab = v, .text = ruby_xmalloc(length + 1), .length = (int32_t)length,
                  .capacity = (int32_t)(length < 1024 ? length + 2 : length / 2),
                  .add_special = add_special, .parse_special = parse_special};
    ++t.owner->users;
    memcpy(t.text, RSTRING_PTR(text), length);
    VALUE result = rb_ensure(tokenize_body, (VALUE)&t, tokenize_free, (VALUE)&t);
    RB_GC_GUARD(model);
    if (RARRAY_LEN(result) == 0 && add_special) rb_raise(rb_eArgError, "empty prompt");
    return result;
}

/* llama.cpp looks an id up without a check, or with one that throws a C++
 * exception through these C frames and ends the process. */
static llama_token token_id(const struct llama_vocab *v, VALUE token) {
    int id = NUM2INT(token);
    if (id < 0 || id >= llama_vocab_n_tokens(v)) rb_raise(rb_eRangeError, "token %d is not in the vocabulary", id);
    return id;
}

static VALUE piece(VALUE self, VALUE model, VALUE token) {
    const struct llama_vocab *v = vocabulary(model);
    llama_token id = token_id(v, token);
    char local[256];
    int n = llama_token_to_piece(v, id, local, sizeof(local), 0, false);
    if (n >= 0) return rb_str_new(local, n);
    VALUE result = rb_str_new(NULL, -n);
    if (llama_token_to_piece(v, id, RSTRING_PTR(result), -n, 0, false) != -n)
        rb_raise(rb_eRuntimeError, "invalid token piece");
    return result;
}

/* The tokens whose text is matched before tokenizing, as llama.cpp does with
 * them: [id, text, user_defined], where only user-defined ones are still matched
 * when parse_special is false. */
static VALUE specials(VALUE self, VALUE model) {
    const struct llama_vocab *v = vocabulary(model);
    VALUE result = rb_ary_new();
    int n = llama_vocab_n_tokens(v);
    for (int id = 0; id < n; ++id) {
        enum llama_token_attr attr = llama_vocab_get_attr(v, id);
        if (!(attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED | LLAMA_TOKEN_ATTR_UNKNOWN))) continue;
        const char *text = llama_vocab_get_text(v, id);
        rb_ary_push(result, rb_ary_new_from_args(3, INT2NUM(id), rb_utf8_str_new_cstr(text),
                                                 (attr & LLAMA_TOKEN_ATTR_USER_DEFINED) ? Qtrue : Qfalse));
    }
    return result;
}

static VALUE eog(VALUE self, VALUE model, VALUE token) {
    const struct llama_vocab *v = vocabulary(model);
    return llama_vocab_is_eog(v, token_id(v, token)) ? Qtrue : Qfalse;
}

void citron_init_vocab(VALUE citron) {
    VALUE mod = rb_define_module_under(citron, "Vocab");
    vocab_class = rb_define_class_under(mod, "Model", rb_cObject);
    rb_undef_alloc_func(vocab_class);
    rb_define_singleton_method(mod, "open", vocab_open, 1);
    rb_define_singleton_method(mod, "close", vocab_close, 1);
    rb_define_singleton_method(mod, "tokens", tokens, -1);
    rb_define_singleton_method(mod, "specials", specials, 1);
    rb_define_singleton_method(mod, "piece", piece, 2);
    rb_define_singleton_method(mod, "eog?", eog, 2);
}
