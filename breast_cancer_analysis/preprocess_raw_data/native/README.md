APU sort fix
============

`apu_label_propagation.c` is vendored from NIAPU tag 1.2:
https://github.com/anuprulez/NIAPU/blob/1.2/src/apu_label_propagation.c

The only algorithm change replaces the recursive last-pivot quicksort with
standard C `qsort` to avoid the original recursion on repeated similarities. Feature selection, normalization, quantiles,
propagation, and class assignment are unchanged. The unused partition
function was removed. Upstream MIT permission is in LICENSE.

Dense APU matrices require O(n^2) memory.
