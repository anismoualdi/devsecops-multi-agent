#include <stdio.h>

int square(int value) {
    return value * value;
}

int main(void) {
    int result = square(7);
    printf("%d\n", result);
    return 0;
}
