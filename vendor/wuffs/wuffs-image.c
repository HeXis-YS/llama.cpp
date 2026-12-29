#include "wuffs-image.h"

#include <limits.h>
#include <stddef.h>

extern int stbi_info_from_memory(const unsigned char * buffer, int len, int * x, int * y, int * components);
extern unsigned char * stbi_load_from_memory(const unsigned char * buffer, int len, int * x, int * y,
                                             int * channels_in_file, int desired_channels);
extern void stbi_image_free(void * data);

int wuffs_image_info_from_memory(const unsigned char * buffer, size_t len, int * x, int * y) {
    if (len > INT_MAX) {
        return 0;
    }
    return stbi_info_from_memory(buffer, (int) len, x, y, NULL);
}

unsigned char * wuffs_image_load_rgb_from_memory(const unsigned char * buffer, size_t len, int * x, int * y) {
    if (len > INT_MAX) {
        return NULL;
    }
    // Composite alpha onto white so transparent regions do not expose garbage RGB.
    unsigned char * data = stbi_load_from_memory(buffer, (int) len, x, y, NULL, 4);
    if (!data) {
        return NULL;
    }

    const size_t n_pixels = (size_t) *x * (size_t) *y;
    for (size_t i = 0; i < n_pixels; i++) {
        const unsigned int a   = data[4 * i + 3];
        const unsigned int inv = 255u - a;
        data[3 * i + 0] = (unsigned char) ((data[4 * i + 0] * a + 255u * inv + 127u) / 255u);
        data[3 * i + 1] = (unsigned char) ((data[4 * i + 1] * a + 255u * inv + 127u) / 255u);
        data[3 * i + 2] = (unsigned char) ((data[4 * i + 2] * a + 255u * inv + 127u) / 255u);
    }
    return data;
}

void wuffs_image_free(void * data) {
    stbi_image_free(data);
}
