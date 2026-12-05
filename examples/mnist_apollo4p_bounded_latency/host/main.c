// host/main.c - generated host test driver: run one plan on N inputs through the host emulation backend.
//   ./gfxc_host <plan> <in.bin> <out.bin> <n>     (n a multiple of A1_W1_MNIST_CNN_BATCH; samples back to back, each the
//   packed bytes of all graph inputs, A1_W1_MNIST_CNN_IN_BYTES; outputs likewise, A1_W1_MNIST_CNN_OUT_BYTES per sample)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gfxc_model.h"

static int mem_powered = -1, mem_retained = -1;
void gfxc_mem_config(int p, int r) { mem_powered = p; mem_retained = r; }


// GFXC_POISON=1: at every step mark k (just before program point k+1) overwrite every arena byte that no buffer of
// the running plan is live in at that point with a varying pattern, so a buffer that the allocator lets another
// buffer reuse while it is still read (wrong lifetime) gives a wrong output instead of passing by luck.
static const gfxc_plan_t *cur_plan;
static int poison;
static unsigned long poisoned;
#ifdef GFXC_STEP_TRACE
void gfxc_step_mark(int k)
{
    static uint8_t live[2][A1_W1_MNIST_CNN_ARENA_GPU > A1_W1_MNIST_CNN_ARENA_CPU ? A1_W1_MNIST_CNN_ARENA_GPU : A1_W1_MNIST_CNN_ARENA_CPU];
    static uint32_t seed = 12345u;
    uint8_t *ar[2] = {a1_w1_mnist_cnn_arena_gpu, a1_w1_mnist_cnn_arena_cpu};
    const uint32_t sz[2] = {A1_W1_MNIST_CNN_ARENA_GPU, A1_W1_MNIST_CNN_ARENA_CPU};
    if (!poison || !cur_plan) return;
    int pt = k + 1;
    memset(live, 0, sizeof live);
    for (int i = 0; i < cur_plan->nbufs; i++) {
        const gfxc_buf_t *b = &cur_plan->bufs[i];
        if (b->first <= pt && pt <= b->last) memset(&live[b->arena][b->off], 1, b->size);
    }
    for (int a = 0; a < 2; a++)
        for (uint32_t j = 0; j < sz[a]; j++)
            if (!live[a][j]) { seed = seed * 1664525u + 1013904223u; ar[a][j] = (uint8_t)(seed >> 24); poisoned++; }
}
#endif

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s plan in.bin out.bin n\n", argv[0]); return 2; }
    const gfxc_plan_t *P = NULL;
    for (int i = 0; i < a1_w1_mnist_cnn_nplans; i++) if (!strcmp(a1_w1_mnist_cnn_plans[i]->name, argv[1])) P = a1_w1_mnist_cnn_plans[i];
    if (!P) { fprintf(stderr, "no plan %s\n", argv[1]); return 2; }
    int n = atoi(argv[4]);
    if (n % A1_W1_MNIST_CNN_BATCH) { fprintf(stderr, "n %% batch != 0\n"); return 2; }
    int8_t *in = malloc((size_t)n * A1_W1_MNIST_CNN_IN_BYTES), *out = malloc((size_t)n * A1_W1_MNIST_CNN_OUT_BYTES);
    FILE *f = fopen(argv[2], "rb");
    if (!f || fread(in, A1_W1_MNIST_CNN_IN_BYTES, n, f) != (size_t)n) { fprintf(stderr, "read %s failed\n", argv[2]); return 2; }
    fclose(f);
    gfx_host_set_rule(A1_W1_MNIST_CNN_RULE);
#ifdef A1_W1_MNIST_CNN_CL_OP_BYTES
    {   // the board image's list heap (VMEM): recording beyond it fails at init, as on the engine
        static const uint32_t ob[5] = A1_W1_MNIST_CNN_CL_OP_BYTES;
        gfx_host_set_heap(P->engine_heap, ob);
    }
#endif
    poison = getenv("GFXC_POISON") && atoi(getenv("GFXC_POISON"));
    gfx_host_set_defer(getenv("GFXC_HOST_DEFER") && atoi(getenv("GFXC_HOST_DEFER")));
    cur_plan = P;
    int e = P->init();
    if (e) { fprintf(stderr, "init failed %d\n", e); return 1; }
    gfx_host_reset_stats();
    for (int i = 0; i < n; i += A1_W1_MNIST_CNN_BATCH)
        if ((e = P->run(in + (size_t)i * A1_W1_MNIST_CNN_IN_BYTES, out + (size_t)i * A1_W1_MNIST_CNN_OUT_BYTES))) {
            fprintf(stderr, "run failed %d at %d\n", e, i); return 1;
        }
    const gfx_host_stats_t *s = gfx_host_stats();
    printf("plan=%s frames=%d submits=%lu ops_executed=%lu power_on=%lu power_gate=%lu px_written=%lu powered=%d "
           "mem_powered=%d mem_retained=%d", P->name, n / A1_W1_MNIST_CNN_BATCH, s->submits, s->ops_executed, s->power_on,
           s->power_gate, s->px_written, gfx_powered(), mem_powered, mem_retained);
    printf(" poisoned=%lu heap=%lu heap_limit=%lu ncl=%d", poisoned, (unsigned long)gfx_host_heap_used(),
           (unsigned long)P->engine_heap, gfx_host_ncl());       // recorded lists: fill,mac_full,mac_lean,lut,other
    for (int i = 0; i < gfx_host_ncl(); i++) {
        const gfx_host_cl_ops_t *c = gfx_host_cl_ops(i);
        printf(" cl%d=%lu,%lu,%lu,%lu,%lu", i, c->fill, c->mac_full, c->mac_lean, c->lut, c->other);
    }
    printf("\n");
    f = fopen(argv[3], "wb");
    fwrite(out, A1_W1_MNIST_CNN_OUT_BYTES, n, f);
    fclose(f);
    return 0;
}
