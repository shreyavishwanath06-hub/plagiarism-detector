#include <stdio.h>

int main() {
    int limit, idx;
    int totalSquares = 0;

    printf("Enter a positive integer: ");
    scanf("%d", &limit);

    for (idx = 1; idx <= limit; idx++) {
        totalSquares = totalSquares + idx * idx;
    }

    printf("Sum of squares from 1 to %d is %d\n", limit, totalSquares);
    return 0;
}
