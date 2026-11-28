#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Maximum additive evidence across intervals. A single inactive second
   separates intervals so the reported boundaries cannot merge ambiguously. */
int best_intervals(double const *input, int n, int minimum, int maximum,
                   double cutoff_logit, double activation, int8_t *output) {
    double *prefix = calloc((size_t)n + 1, sizeof(double));
    double *best = calloc((size_t)n + 1, sizeof(double));
    int *starts = malloc(((size_t)n + 1) * sizeof(int));
    int *queue = malloc(((size_t)n + 1) * sizeof(int));
    if (!prefix || !best || !starts || !queue) {
        free(prefix);
        free(best);
        free(starts);
        free(queue);
        return 1;
    }

    int left = 0, right = 0;
    for (int end = 1; end <= n; end++) {
        prefix[end] = prefix[end - 1] + input[end - 1] - cutoff_logit;
        int enter = end - minimum;
        if (enter >= 0) {
            double value = best[enter > 0 ? enter - 1 : 0] - prefix[enter];
            while (right > left) {
                int prior = queue[right - 1];
                double old = best[prior > 0 ? prior - 1 : 0] - prefix[prior];
                if (old > value) break;
                right--;
            }
            queue[right++] = enter;
        }
        while (left < right && queue[left] < end - maximum) left++;
        best[end] = best[end - 1];
        starts[end] = -1;
        if (left < right) {
            int start = queue[left];
            double candidate = prefix[end] - prefix[start] - activation
                + best[start > 0 ? start - 1 : 0];
            if (candidate > best[end]) {
                best[end] = candidate;
                starts[end] = start;
            }
        }
    }
    memset(output, 0, (size_t)n);
    for (int end = n; end > 0;) {
        int start = starts[end];
        if (start < 0) {
            end--;
            continue;
        }
        memset(output + start, 1, (size_t)(end - start));
        end = start > 0 ? start - 1 : 0;
    }
    free(prefix);
    free(best);
    free(starts);
    free(queue);
    return 0;
}
