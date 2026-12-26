# MIPS RBF SVM (MARS 4.5)
# Dataset format: first line "n d", then n lines "label x1 ... xd"
# Labels must be -1 or +1.  Lines beginning with # are comments.

.data
n_samples:      .word 0
n_features:     .word 0
data_loaded:    .word 0
model_trained:  .word 0
n_sv:           .word 0
sweeps_used:    .word 0
max_sweeps:     .word 2000
best_j:         .word 0
best_yj:        .word 0
parse_ptr:      .word 0
in_fd:          .word 0
in_pos:         .word 0
in_len:         .word 0

.align 3
d_zero:     .double 0.0
d_one:      .double 1.0
d_two:      .double 2.0
d_half:     .double 0.5
d_ten:      .double 10.0
d_tenth:    .double 0.1
d_hundred:  .double 100.0
d_neg700:   .double -700.0
d_log2e:    .double 1.4426950408889634
d_ln2:      .double 0.6931471805599453
d_c8:       .double 2.48015873015873e-5
d_c7:       .double 1.984126984126984e-4
d_c6:       .double 1.388888888888889e-3
d_c5:       .double 8.333333333333333e-3
d_c4:       .double 4.166666666666667e-2
d_c3:       .double 1.666666666666667e-1
d_c2:       .double 0.5

param_C:    .double 1.0
param_gamma:.double 0.5
param_tol:  .double 0.0001
eps_alpha:  .double 1.0e-12
eta_eps:    .double -1.0e-12
small_alpha:.double 1.0e-12

bias:          .double 0.0
best_aj:       .double 0.0
best_aj_new:   .double 0.0

.align 2
y_data:     .space 256
krow:       .space 1024
x_query:    .space 128
x_data:     .space 32768
kernel:     .space 131584

.align 3
alpha:      .space 2048
err_cache:  .space 2048

# Text buffers
pathbuf:    .space 512
linebuf:    .space 2048
filebuf:    .space 4096
