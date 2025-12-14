//THIS SHOULD BE LABELLED AS PLAGIARISM 1 IN TRAINING.

#include <stdio.h>

int main() {
    int limit, index, total = 0;
    printf("Enter a positive integer: ");
    scanf("%d", &limit);

    for (index = 1; index <= limit; index++) {
        total = total + index;
    }

    printf("Sum from 1 to %d is %d\n", limit, total);
    return 0;
}
