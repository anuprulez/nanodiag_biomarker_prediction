APU sort fix
============

`apu_label_propagation.c` is vendored from NIAPU tag 1.2:
https://github.com/anuprulez/NIAPU/blob/1.2/src/apu_label_propagation.c

The only algorithm change replaces the recursive last-pivot quicksort with
standard C `qsort`, removing pathological recursion and quadratic sorting
on repeated similarities. Feature selection, normalization, quantiles,
propagation, and class assignment are unchanged. The unused partition
function was removed. Upstream MIT permission is in LICENSE.

The BC preprocessing wrapper builds this source in a temporary directory for
each label-assignment call. A C compiler (`cc` or `gcc`) is required. The Conda
executable is left untouched. Dense APU matrices still require O(n^2) memory.

To rerun only labels using existing NeDBIT features (no array preprocessing):

```sh
cc -O2 apu_label_propagation.c -lm -o /tmp/apu-label-propagation-fixed
/tmp/apu-label-propagation-fixed /path/to/nedbit_features_bc_train.csv 1 /path/to/out_gene_rankings_bc_train.csv 0.05 0.2
```
