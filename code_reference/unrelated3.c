#include <stdio.h>

int main() {
    int n, i;
    int oddCount = 0;

    printf("Enter a positive integer: ");
    scanf("%d", &n);

    for (i = 1; i <= n; i++) {
        if (i % 2 != 0) {
            oddCount++;
        }
    }

    printf("Number of odd values from 1 to %d is %d\n", n, oddCount);
    return 0;
}
