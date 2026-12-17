// dsp.c - fast sound engine (stereo interleaved float32)
#include <math.h>
#include <stdlib.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

// ---- equalizer: chain of biquads. c = 5 numbers per section (b0 b1 b2 a1 a2), s = 4 states per section
EXPORT void eq_run(float *x, int n, const float *c, float *s, int ns) {
  for (int k = 0; k < ns; k++) {
    double b0 = c[5*k], b1 = c[5*k+1], b2 = c[5*k+2], a1 = c[5*k+3], a2 = c[5*k+4];
    double z1l = s[4*k], z1r = s[4*k+1], z2l = s[4*k+2], z2r = s[4*k+3];
    for (int i = 0; i < n; i++) {
      double l = x[2*i], r = x[2*i+1];
      double yl = b0*l + z1l; z1l = b1*l - a1*yl + z2l; z2l = b2*l - a2*yl;
      double yr = b0*r + z1r; z1r = b1*r - a1*yr + z2r; z2r = b2*r - a2*yr;
      x[2*i] = (float)yl; x[2*i+1] = (float)yr;
    }
    // flush tiny numbers (slow on weak CPUs)
    s[4*k]   = fabs(z1l) < 1e-18 ? 0 : (float)z1l;  s[4*k+1] = fabs(z1r) < 1e-18 ? 0 : (float)z1r;
    s[4*k+2] = fabs(z2l) < 1e-18 ? 0 : (float)z2l;  s[4*k+3] = fabs(z2r) < 1e-18 ? 0 : (float)z2r;
  }
}

// ---- compressor (peak follower). thr linear, att/rel = smoothing coefficients
EXPORT void comp_run(float *x, int n, float *env, float thr, float ratio, float att, float rel) {
  float e = env[0], ex = 1.0f / ratio - 1.0f;
  for (int i = 0; i < n; i++) {
    float lv = fmaxf(fabsf(x[2*i]), fabsf(x[2*i+1]));
    float cf = lv > e ? att : rel;
    e = cf * e + (1.0f - cf) * lv;
    if (e > thr) { float g = powf(e / thr, ex); x[2*i] *= g; x[2*i+1] *= g; }
  }
  env[0] = e < 1e-18f ? 0 : e;
}

// ---- reverb / echo (Freeverb style: 8 combs + 4 allpass per side)
typedef struct { int n, i; float f; float *b; } Cmb;
typedef struct { int n, i; float *b; } Apf;
typedef struct { Cmb c[2][8]; Apf a[2][4]; } Rev;
static const int CT[8] = {1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617};
static const int AT[4] = {556, 441, 341, 225};

EXPORT Rev *rev_new(int sr) {
  Rev *r = (Rev *)calloc(1, sizeof(Rev));
  float k = sr / 44100.0f;
  for (int ch = 0; ch < 2; ch++) {
    for (int j = 0; j < 8; j++) { int n = (int)((CT[j] + 23*ch) * k); r->c[ch][j].n = n; r->c[ch][j].b = (float *)calloc(n, sizeof(float)); }
    for (int j = 0; j < 4; j++) { int n = (int)((AT[j] + 23*ch) * k); r->a[ch][j].n = n; r->a[ch][j].b = (float *)calloc(n, sizeof(float)); }
  }
  return r;
}
EXPORT void rev_free(Rev *r) {
  if (!r) return;
  for (int ch = 0; ch < 2; ch++) {
    for (int j = 0; j < 8; j++) free(r->c[ch][j].b);
    for (int j = 0; j < 4; j++) free(r->a[ch][j].b);
  }
  free(r);
}
EXPORT void rev_run(Rev *r, const float *in, float *out, int n, float room, float damp) {
  float fb = 0.7f + 0.28f * room;
  for (int i = 0; i < n; i++) {
    float inp = (in[2*i] + in[2*i+1]) * 0.015f + 1e-20f;
    for (int ch = 0; ch < 2; ch++) {
      float acc = 0;
      for (int j = 0; j < 8; j++) {
        Cmb *c = &r->c[ch][j]; float y = c->b[c->i];
        c->f = y * (1.0f - damp) + c->f * damp;
        c->b[c->i] = inp + c->f * fb;
        if (++c->i >= c->n) c->i = 0;
        acc += y;
      }
      for (int j = 0; j < 4; j++) {
        Apf *a = &r->a[ch][j]; float bo = a->b[a->i];
        float y = -acc + bo;
        a->b[a->i] = acc + bo * 0.5f;
        if (++a->i >= a->n) a->i = 0;
        acc = y;
      }
      out[2*i + ch] = acc * 3.0f;
    }
  }
}
