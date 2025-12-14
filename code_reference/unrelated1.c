//This is a non-plagiarized (0) negative example.

#include <stdio.h>

int main() {
    int n, i;
    long long fact = 1;
    printf("Enter a positive integer: ");
    scanf("%d", &n);

    for (i = 1; i <= n; i++) {
        fact = fact * i;
    }

    printf("Factorial of %d is %lld\n", n, fact);
    return 0;
}
