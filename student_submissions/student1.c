#include <stdio.h>

int main() {
    int max, k, sum = 0;
    printf("Enter a positive integer: ");
    scanf("%d", &max);

    for (k = 1; k <= max; k++) {
        sum = sum + k;
    }

    printf("Sum from 1 to %d is %d\n", max, sum);
    return 0;
}
