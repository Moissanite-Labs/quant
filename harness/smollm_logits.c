// SPDX-License-Identifier: Apache-2.0
// CPU probe for the stock llama.cpp b13171 API. Write IDs, then next-token logits.
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>

enum { PROMPT = 512 };
static void log_message(enum ggml_log_level level, const char *text, void *user) {
    (void) user;
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        fprintf(stderr, "llama.cpp warning/error: %s", text);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    FILE *input = fopen(argv[2], "rb");
    char text[65536];
    if (!input) return 1;
    size_t length = fread(text, 1, sizeof(text), input);
    if (ferror(input) || !feof(input) || fclose(input)) return 1;
    llama_log_set(log_message, NULL);
    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const struct llama_vocab *vocab = llama_model_get_vocab(model);
    llama_token ids[65536];
    int count = llama_tokenize(vocab, text, (int) length, ids, 65536, true, true);
    if (count < PROMPT) return 1;
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = PROMPT;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    for (llama_pos i = 0; i < PROMPT; ++i) {
        int idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &i)) return 1;
    }
    if (!llama_batch_ext_set_output_logits(batch, PROMPT - 1, true) ||
        llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)) return 1;
    const float *logits = llama_get_logits_ith(ctx, -1);
    size_t n = llama_vocab_n_tokens(vocab);
    FILE *out = fopen(argv[3], "wb");
    if (!out || !logits || fwrite(ids, sizeof(*ids), PROMPT, out) != PROMPT ||
        fwrite(logits, sizeof(*logits), n, out) != n || fclose(out)) return 1;
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
