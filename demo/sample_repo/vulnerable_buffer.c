#include <stdio.h>
#include <string.h>

void copy_name(char *name) {
    char buffer[16];
    strcpy(buffer, name);
    printf("%s\n", buffer);
}

void read_input(void) {
    char line[64];
    gets(line);
    printf("%s\n", line);
}
