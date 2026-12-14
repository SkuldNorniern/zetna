__constant__ signed char IQ4[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                    1,    13,   25,  38,  53,  69,  89,  113};

/// IQ3 codebooks: each word is four magnitudes, the first in its low byte.
__constant__ unsigned int IQ3XXS_GRID[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04
};
__constant__ unsigned int IQ3S_GRID[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101
};

__device__ __forceinline__ void scale_min_k4(int j, const unsigned char* q, float& sc, float& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

enum { Q5_0 = 6, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ3_XXS = 18, IQ4_NL = 20, IQ3_S = 21, IQ4_XS = 23 };

template <int T> struct Layout;
template <> struct Layout<Q5_0> { static constexpr int E = 32, B = 22; };
template <> struct Layout<Q8_0> { static constexpr int E = 32, B = 34; };
template <> struct Layout<IQ4_NL> { static constexpr int E = 32, B = 18; };
template <> struct Layout<Q4_K> { static constexpr int E = 256, B = 144; };
template <> struct Layout<Q5_K> { static constexpr int E = 256, B = 176; };
template <> struct Layout<Q6_K> { static constexpr int E = 256, B = 210; };
template <> struct Layout<IQ4_XS> { static constexpr int E = 256, B = 136; };
template <> struct Layout<IQ3_XXS> { static constexpr int E = 256, B = 98; };
template <> struct Layout<IQ3_S> { static constexpr int E = 256, B = 110; };

template <int T>
__device__ __forceinline__ void chunk(const unsigned char* row, unsigned int c, float* y) {
    constexpr int E = Layout<T>::E, B = Layout<T>::B;
    const unsigned char* b = row + (size_t)(c * 32 / E) * B;
    const int j = (c * 32 % E) / 32;
    if constexpr (T == Q8_0) {
        float d = half_at(b);
        for (int l = 0; l < 32; ++l) y[l] = d * (float)(signed char)b[2 + l];
    } else if constexpr (T == Q5_0) {
        float d = half_at(b);
        unsigned int qh = b[2] | (b[3] << 8) | (b[4] << 16) | ((unsigned int)b[5] << 24);
        for (int l = 0; l < 16; ++l) {
            y[l] = d * (float)((int)((b[6 + l] & 0xF) | (((qh >> l) & 1) << 4)) - 16);
            y[l + 16] = d * (float)((int)((b[6 + l] >> 4) | (((qh >> (l + 16)) & 1) << 4)) - 16);
        }
    } else if constexpr (T == IQ4_NL) {
        float d = half_at(b);
        for (int l = 0; l < 16; ++l) {
            y[l] = d * IQ4[b[2 + l] & 0xF];
            y[l + 16] = d * IQ4[b[2 + l] >> 4];
        }
    } else if constexpr (T == Q4_K) {
        float d = half_at(b), dmin = half_at(b + 2), sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const unsigned char* q = b + 16 + 32 * (j / 2);
        float a = d * sc, o = dmin * m;
        for (int l = 0; l < 32; ++l) y[l] = a * (float)((j & 1) ? (q[l] >> 4) : (q[l] & 0xF)) - o;
    } else if constexpr (T == Q5_K) {
        float d = half_at(b), dmin = half_at(b + 2), sc, m;
        scale_min_k4(j, b + 4, sc, m);
        const unsigned char* qh = b + 16;
        const unsigned char* q = b + 48 + 32 * (j / 2);
        float a = d * sc, o = dmin * m;
        for (int l = 0; l < 32; ++l) {
            int lo = (j & 1) ? (q[l] >> 4) : (q[l] & 0xF);
            int hi = (qh[l] >> j) & 1;
            y[l] = a * (float)(lo + 16 * hi) - o;
        }
    } else if constexpr (T == Q6_K) {
        float d = half_at(b + 208);
        int half = j / 4, part = j % 4;
        const unsigned char* ql = b + half * 64;
        const unsigned char* qh = b + 128 + half * 32;
        const signed char* sc = (const signed char*)(b + 192 + half * 8);
        for (int l = 0; l < 32; ++l) {
            int low = (part & 1) ? ql[l + 32] : ql[l];
            low = (part & 2) ? (low >> 4) : (low & 0xF);
            int hi = (qh[l] >> (2 * part)) & 3;
            y[l] = d * (float)sc[l / 16 + 2 * part] * (float)((low | (hi << 4)) - 32);
        }
    } else if constexpr (T == IQ4_XS) {
        float d = half_at(b);
        unsigned int sh = b[2] | (b[3] << 8);
        int ls = ((b[4 + j / 2] >> (4 * (j % 2))) & 0xF) | (((sh >> (2 * j)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        const unsigned char* q = b + 8 + j * 16;
        for (int l = 0; l < 16; ++l) {
            y[l] = dl * IQ4[q[l] & 0xF];
            y[l + 16] = dl * IQ4[q[l] >> 4];
        }
    }
}

template <int T>
__device__ __forceinline__ const unsigned char* row_ptr(const unsigned char* w, unsigned int row,
                                                        unsigned int cols) {
    return w + (size_t)row * (cols / Layout<T>::E) * Layout<T>::B;
}

template <int T>
__device__ void gemv(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                     const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                     unsigned int r1, unsigned int r2, unsigned int cols) {
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = m.block * 8 + g;
    if (row >= m.rows) return;
    const unsigned char* r = row_ptr<T>(m.w, row, cols);
    float sum = 0.f, v[32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        chunk<T>(r, c, v);
        const float* xv = x + c * 32;
        for (int l = 0; l < 32; ++l) sum += v[l] * xv[l];
    }
    for (int off = 16; off > 0; off >>= 1) sum += SHFL_XOR(sum, off, 32);
    if (lane == 0) m.y[row] = sum;
}

template <int T, int R, int W>
__device__ void gemv_rows(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8 * W);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row0 = m.block * 8 * W + g * W;
    if (row0 >= m.rows) return;
    unsigned int live = min((unsigned int)W, m.rows - row0);
    float acc[W][R] = {}, v[W][32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        for (int w = 0; w < W; ++w) {
            if (w < (int)live) {
                chunk<T>(row_ptr<T>(m.w, row0 + w, cols), c, v[w]);
            } else {
                for (int l = 0; l < 32; ++l) v[w][l] = 0.f;
            }
        }
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            const float4* xv = (const float4*)(x + (size_t)i * cols + c * 32);
            for (int q = 0; q < 8; ++q) {
                float4 a = xv[q];
                for (int w = 0; w < W; ++w) {
                    float s = acc[w][i];
                    s += v[w][4 * q] * a.x;
                    s += v[w][4 * q + 1] * a.y;
                    s += v[w][4 * q + 2] * a.z;
                    s += v[w][4 * q + 3] * a.w;
                    acc[w][i] = s;
                }
            }
        }
    }
    for (int i = 0; i < R; ++i) {
        if (i >= (int)n) break;
        for (int w = 0; w < W; ++w) {
            float t = acc[w][i];
            for (int off = 16; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
            if (lane == 0 && w < (int)live) m.y[(size_t)i * m.rows + row0 + w] = t;
        }
    }
}

__device__ __forceinline__ int dot4(int a, int b, int c) {
#if defined(__CUDACC__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#elif defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    for (int i = 0; i < 4; ++i) c += (int)(signed char)(a >> 8 * i) * (int)(signed char)(b >> 8 * i);
    return c;
#endif
}

/// Element `i` of `total` into the int8 layout of `quantize_q8`; each wave
/// holds one block of 32 consecutive elements.
__device__ __forceinline__ void q8_store(float v, unsigned int i, signed char* xq, unsigned int total) {
    float a = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, SHFL_XOR(a, off, 32));
    float d = a / 127.f;
    int q = d > 0.f ? __float2int_rn(v / d) : 0;
    xq[i] = (signed char)q;
    int s = q;
    for (int off = 16; off > 0; off >>= 1) s += SHFL_XOR(s, off, 32);
    if ((threadIdx.x & 31) == 0) ((float2*)(xq + total))[i / 32] = make_float2(d, d * (float)s);
}

/// `x` rows as int8 blocks of 32 at `xq`, then each block's (scale, scale * sum) after
/// the `n * cols` bytes.
extern "C" __global__ __launch_bounds__(256) void quantize_q8(const float* x, signed char* xq, unsigned int n,
                                                              unsigned int cols) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * cols) return;
    q8_store(x[i], i, xq, n * cols);
}

template <int T> struct Q8Unit;
template <> struct Q8Unit<Q8_0> {
    static constexpr int ELEMS = 32;
    int q[8];
    float d;
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned short* b = (const unsigned short*)(row + (size_t)u * 34);
        d = (float)f16_bits(b[0]);
        for (int k = 0; k < 8; ++k) q[k] = (int)(b[1 + 2 * k] | ((unsigned int)b[2 + 2 * k] << 16));
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 32);
        int4 x0 = xs[0], x1 = xs[1];
        int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        int s = 0;
        for (int k = 0; k < 8; ++k) s = dot4(q[k], xv[k], s);
        return d * xd[u].x * (float)s;
    }
};
/// Q5_0 unit: one block, low nibbles of `qs` with `qh` bits 0..15 then high nibbles with 16..31.
template <> struct Q8Unit<Q5_0> {
    static constexpr int ELEMS = 32;
    int q[8];
    float d;
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned short* b = (const unsigned short*)(row + (size_t)u * 22);
        d = (float)f16_bits(b[0]);
        unsigned int qh = b[1] | ((unsigned int)b[2] << 16);
        for (int k = 0; k < 4; ++k) {
            unsigned int qs = b[3 + 2 * k] | ((unsigned int)b[4 + 2 * k] << 16);
            int lo = 0, hi = 0;
            for (int i = 0; i < 4; ++i) {
                unsigned int j = 4 * k + i, nib = (qs >> (8 * i)) & 0xFFu;
                int l = (int)((nib & 15u) | (((qh >> j) & 1u) << 4)) - 16;
                int h = (int)((nib >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                lo |= (l & 0xFF) << (8 * i);
                hi |= (h & 0xFF) << (8 * i);
            }
            q[k] = lo;
            q[k + 4] = hi;
        }
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 32);
        int4 x0 = xs[0], x1 = xs[1];
        int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        int s = 0;
        for (int k = 0; k < 8; ++k) s = dot4(q[k], xv[k], s);
        return d * xd[u].x * (float)s;
    }
};

/// Q4_K unit: a superblock quarter, sub-blocks 2q (low nibbles) and 2q + 1 (high).
template <> struct Q8Unit<Q4_K> {
    static constexpr int ELEMS = 64;
    int lo[8], hi[8];
    float a0, a1, b0, b1;
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 144;
        unsigned int q = u % 4;
        int4 h = *(const int4*)blk;
        int4 a = *(const int4*)(blk + 16 + 32 * q);
        int4 b = *(const int4*)(blk + 32 + 32 * q);
        int w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        for (int k = 0; k < 8; ++k) {
            lo[k] = w[k] & 0x0F0F0F0F;
            hi[k] = (w[k] >> 4) & 0x0F0F0F0F;
        }
        auto at = [&](unsigned int k) {
            int v = k < 4 ? h.y : k < 8 ? h.z : h.w;
            return (v >> 8 * (k % 4)) & 0xFF;
        };
        auto scale = [&](unsigned int j, float& sc, float& m) {
            if (j < 4) {
                sc = at(j) & 63;
                m = at(j + 4) & 63;
            } else {
                sc = (at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4);
                m = (at(j + 4) >> 4) | ((at(j) >> 6) << 4);
            }
        };
        float sc0, m0, sc1, m1;
        scale(2 * q, sc0, m0);
        scale(2 * q + 1, sc1, m1);
        unsigned int hd = (unsigned int)h.x;
        float d = (float)f16_bits(hd & 0xFFFF), dmin = (float)f16_bits(hd >> 16);
        a0 = d * sc0; a1 = d * sc1; b0 = dmin * m0; b1 = dmin * m1;
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 64);
        int4 x0 = xs[0], x1 = xs[1], x2 = xs[2], x3 = xs[3];
        float4 dd = *(const float4*)(xd + (size_t)u * 2);
        int xl[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        int xh[8] = {x2.x, x2.y, x2.z, x2.w, x3.x, x3.y, x3.z, x3.w};
        int s0 = 0, s1 = 0;
        for (int k = 0; k < 8; ++k) {
            s0 = dot4(lo[k], xl[k], s0);
            s1 = dot4(hi[k], xh[k], s1);
        }
        return a0 * dd.x * (float)s0 + a1 * dd.z * (float)s1 - (b0 * dd.y + b1 * dd.w);
    }
};
/// Q6_K unit: 16 elements of each of a superblock half's 4 sub-blocks.
template <> struct Q8Unit<Q6_K> {
    static constexpr int ELEMS = 64;
    int A[4], B[4], H[4], S;
    float d;
    __device__ static int at(const unsigned char* p) {
        const unsigned short* s = (const unsigned short*)p;
        return (int)(s[0] | ((unsigned int)s[1] << 16));
    }
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 210;
        unsigned int h = (u % 4) / 2, l0 = (u % 2) * 16;
        const unsigned char* ql = blk + h * 64 + l0;
        const unsigned char* qh = blk + 128 + h * 32 + l0;
        for (int k = 0; k < 4; ++k) {
            A[k] = at(ql + 4 * k);
            B[k] = at(ql + 32 + 4 * k);
            H[k] = at(qh + 4 * k);
        }
        const unsigned char* sc = blk + 192 + h * 8 + (u % 2);
        S = sc[0] | (sc[2] << 8) | (sc[4] << 16) | (sc[6] << 24);
        d = (float)f16_bits(*(const unsigned short*)(blk + 208));
    }
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        unsigned int b = u / 4, h = (u % 4) / 2, l0 = (u % 2) * 16;
        float r = 0.f;
        for (int p = 0; p < 4; ++p) {
            unsigned int j = 4 * h + p;
            int4 x = *(const int4*)(xq + (size_t)b * 256 + j * 32 + l0);
            int xv[4] = {x.x, x.y, x.z, x.w};
            int s = 0;
            for (int k = 0; k < 4; ++k) {
                int lo = p & 1 ? B[k] : A[k];
                lo = p & 2 ? (lo >> 4) & 0x0F0F0F0F : lo & 0x0F0F0F0F;
                int hi = ((H[k] >> (2 * p)) << 4) & 0x30303030;
                int q = (((lo | hi) | 0x80808080) - 0x20202020) ^ 0x80808080;
                s = dot4(q, xv[k], s);
            }
            r += (float)(signed char)(S >> 8 * p) * xd[b * 8 + j].x * (float)s;
        }
        return d * r;
    }
};

/// Two 32-weight sub-blocks as int8 words, each with its own scale.
struct Q8Pair {
    static constexpr int ELEMS = 64;
    int q[16];
    float d[2];
    __device__ float dot(unsigned int u, const signed char* xq, const float2* xd) const {
        const int4* xs = (const int4*)(xq + (size_t)u * 64);
        float r = 0.f;
        for (int h = 0; h < 2; ++h) {
            int4 x0 = xs[2 * h], x1 = xs[2 * h + 1];
            int xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            int s = 0;
            for (int k = 0; k < 8; ++k) s = dot4(q[8 * h + k], xv[k], s);
            r += d[h] * xd[u * 2 + h].x * (float)s;
        }
        return r;
    }
};
/// Codebook word `g` with each byte negated where its bit of `s` is set; no
/// magnitude is zero, so no byte carries.
__device__ __forceinline__ int grid_signed(unsigned int g, unsigned int s) {
    unsigned int m = (((s & 0xF) * 0x00204081u) & 0x01010101u) * 0xFFu;
    return (int)((g ^ m) + (m & 0x01010101u));
}
/// IQ3_XXS unit: sub-blocks 2q and 2q + 1 of a superblock; each `aux` word is
/// a 4-bit scale above four 7-bit sign codes with an even-parity eighth sign.
template <> struct Q8Unit<IQ3_XXS> : Q8Pair {
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 98;
        float dd = half_at(blk);
        for (int h = 0; h < 2; ++h) {
            unsigned int ib = (u % 4) * 2 + h;
            const unsigned char* qs = blk + 2 + ib * 8;
            const unsigned char* a = blk + 66 + ib * 4;
            unsigned int aux = a[0] | (a[1] << 8) | (a[2] << 16) | ((unsigned int)a[3] << 24);
            d[h] = dd * (0.5f + (float)(aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                unsigned int s = (aux >> (7 * l)) & 127, p = s ^ (s >> 4);
                p ^= p >> 2;
                s |= ((p ^ (p >> 1)) & 1) << 7;
                q[8 * h + 2 * l] = grid_signed(IQ3XXS_GRID[qs[2 * l]], s);
                q[8 * h + 2 * l + 1] = grid_signed(IQ3XXS_GRID[qs[2 * l + 1]], s >> 4);
            }
        }
    }
};
/// IQ3_S unit: as IQ3_XXS, with a ninth index bit in `qh` and a sign byte per
/// eight weights.
template <> struct Q8Unit<IQ3_S> : Q8Pair {
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 110;
        float dd = half_at(blk);
        for (int h = 0; h < 2; ++h) {
            unsigned int ib = (u % 4) * 2 + h, qh = blk[66 + ib];
            const unsigned char* qs = blk + 2 + ib * 8;
            const unsigned char* sg = blk + 74 + ib * 4;
            d[h] = dd * (float)(1 + 2 * ((blk[106 + u % 4] >> (4 * h)) & 0xF));
            for (int l = 0; l < 4; ++l) {
                unsigned int i0 = qs[2 * l] | ((qh << (8 - 2 * l)) & 256);
                unsigned int i1 = qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256);
                q[8 * h + 2 * l] = grid_signed(IQ3S_GRID[i0], sg[l]);
                q[8 * h + 2 * l + 1] = grid_signed(IQ3S_GRID[i1], sg[l] >> 4);
            }
        }
    }
};
/// IQ4_XS unit: sub-blocks 2q and 2q + 1 of a superblock, low nibbles then high.
template <> struct Q8Unit<IQ4_XS> : Q8Pair {
    __device__ void load(const unsigned char* row, unsigned int u) {
        const unsigned char* blk = row + (size_t)(u / 4) * 136;
        float dd = half_at(blk);
        unsigned int sh = blk[2] | (blk[3] << 8);
        for (int h = 0; h < 2; ++h) {
            unsigned int ib = (u % 4) * 2 + h;
            int ls = ((blk[4 + u % 4] >> (4 * h)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            d[h] = dd * (float)(ls - 32);
            const unsigned char* qs = blk + 8 + ib * 16;
            for (int k = 0; k < 4; ++k) {
                unsigned int lo = 0, hi = 0;
                for (int e = 0; e < 4; ++e) {
                    unsigned int b = qs[4 * k + e];
                    lo |= (unsigned int)(unsigned char)IQ4[b & 0xF] << (8 * e);
                    hi |= (unsigned int)(unsigned char)IQ4[b >> 4] << (8 * e);
                }
                q[8 * h + k] = (int)lo;
                q[8 * h + 4 + k] = (int)hi;
            }
        }
    }
};

/// `gemv_rows` over int8 `xq` from `quantize_q8`, by int8 dot products.
template <int T, int R, int W>
__device__ void gemv_q8(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                        const signed char* xq, float* y0, float* y1, float* y2, unsigned int r0,
                        unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    unsigned int units = cols / Q8Unit<T>::ELEMS;
    unsigned int span = lane_span(units), per = 32 / span;
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 8 * W * per);
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x % span, sub = (threadIdx.x & 31) / span;
    unsigned int row0 = ((m.block * 8 + g) * per + sub) * W;
    if ((m.block * 8 + g) * per * W >= m.rows) return;
    const float2* xd = (const float2*)(xq + (size_t)n * cols);
    float acc[W][R] = {};
    for (unsigned int u = lane; u < units; u += span) {
        Q8Unit<T> wv[W];
        for (int w = 0; w < W; ++w) wv[w].load(row_ptr<T>(m.w, min(row0 + w, m.rows - 1), cols), u);
        for (int i = 0; i < R; ++i) {
            if (i >= (int)n) break;
            for (int w = 0; w < W; ++w)
                acc[w][i] += wv[w].dot(u, xq + (size_t)i * cols, xd + (size_t)i * cols / 32);
        }
    }
    for (int i = 0; i < R; ++i) {
        if (i >= (int)n) break;
        for (int w = 0; w < W; ++w) {
            float t = acc[w][i];
            for (unsigned int off = span / 2; off > 0; off >>= 1) t += SHFL_XOR(t, off, 32);
            if (lane == 0 && row0 + w < m.rows) m.y[(size_t)i * m.rows + row0 + w] = t;
        }
    }
}

#if ZETNA_WMMA
template <int T>
__device__ void gemv_wmma(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    constexpr int TK = 256, P = TK + 8;
    __shared__ f16 xs[16][P];
    __shared__ f16 ws[4][16][P];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, g = tid >> 5, lane = tid & 31;
    unsigned int out0 = m.block * 64 + g * 16;
    f8 acc = {};
    float v[32];
    for (unsigned int e = tid; e < (16 - n) * (TK / 8); e += 128)
        *(h8*)&xs[n + e / (TK / 8)][(e % (TK / 8)) * 8] = h8{};
    for (unsigned int k0 = 0; k0 < cols; k0 += TK) {
        for (unsigned int e = tid; e < n * (TK / 8); e += 128) {
            unsigned int i = e / (TK / 8), k = (e % (TK / 8)) * 8;
            h8 h = {};
            if (k0 + k < cols) {
                const float4* src = (const float4*)(x + (size_t)i * cols + k0 + k);
                float4 q0 = src[0], q1 = src[1];
                h = h8{(f16)q0.x, (f16)q0.y, (f16)q0.z, (f16)q0.w,
                       (f16)q1.x, (f16)q1.y, (f16)q1.z, (f16)q1.w};
            }
            *(h8*)&xs[i][k] = h;
        }
        for (int j = 0; j < 4; ++j) {
            unsigned int row = (lane >> 3) + 4 * j, c = (k0 / 32) + (lane & 7);
            unsigned int o = out0 + row;
            if (o < m.rows && c < cols / 32) {
                chunk<T>(row_ptr<T>(m.w, o, cols), c, v);
            } else {
                for (int l = 0; l < 32; ++l) v[l] = 0.f;
            }
            for (int q = 0; q < 4; ++q) {
                h8 h;
                for (int e = 0; e < 8; ++e) h[e] = (f16)v[q * 8 + e];
                *(h8*)&ws[g][row][(lane & 7) * 32 + q * 8] = h;
            }
        }
        __syncthreads();
        for (int kk = 0; kk < TK / 16; ++kk) {
            h8 a = *(const h8*)&xs[lane & 15][kk * 16 + (lane >> 4) * 8];
            h8 b = *(const h8*)&ws[g][lane & 15][kk * 16 + (lane >> 4) * 8];
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, acc);
        }
        __syncthreads();
    }
    unsigned int o = out0 + (lane & 15);
    if (o >= m.rows) return;
    for (int e = 0; e < 8; ++e) {
        unsigned int i = (lane >> 4) * 8 + e;
        if (i < n) m.y[(size_t)i * m.rows + o] = acc[e];
    }
}
#endif

template <int T>
__device__ void gemv_silu(const unsigned char* w, const float* gate, const float* up, float* y,
                          unsigned int rows, unsigned int cols) {
    unsigned int g = threadIdx.x / 32, lane = threadIdx.x & 31;
    unsigned int row = blockIdx.x * 8 + g;
    if (row >= rows) return;
    const unsigned char* r = row_ptr<T>(w, row, cols);
    float sum = 0.f, v[32];
    for (unsigned int c = lane; c < cols / 32; c += 32) {
        chunk<T>(r, c, v);
        for (int l = 0; l < 32; ++l) {
            float gv = gate[c * 32 + l];
            sum += v[l] * (gv / (1.f + __expf(-gv)) * up[c * 32 + l]);
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += SHFL_XOR(sum, off, 32);
    if (lane == 0) y[row] = sum;
}

template <int T>
__device__ void gemm(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                     const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                     unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    __shared__ float xs[32][68];
    __shared__ float ws[32][68];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    float acc[4][4] = {};
    for (unsigned int c = 0; c < cols / 32; ++c) {
        if (tid < 64) {
            float v[32];
            if (o0 + tid < m.rows) {
                chunk<T>(row_ptr<T>(m.w, o0 + tid, cols), c, v);
            } else {
                for (int l = 0; l < 32; ++l) v[l] = 0.f;
            }
            for (int l = 0; l < 32; ++l) ws[l][tid] = v[l];
        } else {
            for (unsigned int e = tid - 64; e < 64 * 32; e += 192) {
                unsigned int r = e >> 5, k = e & 31;
                xs[k][r] = m0 + r < n ? x[(size_t)(m0 + r) * cols + c * 32 + k] : 0.f;
            }
        }
        __syncthreads();
        for (unsigned int k = 0; k < 32; ++k) {
            float a[4], b[4];
            for (int i = 0; i < 4; ++i) a[i] = xs[k][ty * 4 + i];
            for (int j = 0; j < 4; ++j) b[j] = ws[k][tx * 4 + j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; ++i) {
        unsigned int r = m0 + ty * 4 + i;
        if (r >= n) continue;
        for (int j = 0; j < 4; ++j) {
            unsigned int o = o0 + tx * 4 + j;
            if (o < m.rows) m.y[(size_t)r * m.rows + o] = acc[i][j];
        }
    }
}

#if ZETNA_WMMA
template <int T>
__device__ void gemm_wmma(const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,
                          const float* x, float* y0, float* y1, float* y2, unsigned int r0,
                          unsigned int r1, unsigned int r2, unsigned int n, unsigned int cols) {
    __shared__ f16 as[64][72];
    __shared__ f16 bs[64][72];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    unsigned int slot = tid & 63, half = tid >> 6;
    unsigned int chunks = cols / 32;
    f8 acc[2][2] = {};
    for (unsigned int c0 = 0; c0 < chunks; c0 += 2) {
        unsigned int c = c0 + half;
        float v[32];
        if (o0 + slot < m.rows && c < chunks) {
            chunk<T>(row_ptr<T>(m.w, o0 + slot, cols), c, v);
        } else {
            for (int l = 0; l < 32; ++l) v[l] = 0.f;
        }
        for (int l = 0; l < 32; ++l) bs[slot][half * 32 + l] = (f16)v[l];
        bool live = m0 + slot < n && c < chunks;
        const float* src = x + (size_t)(m0 + slot) * cols + c * 32;
        for (int l = 0; l < 32; ++l) as[slot][half * 32 + l] = live ? (f16)src[l] : (f16)0.f;
        __syncthreads();
        for (int kk = 0; kk < 4; ++kk) {
            h8 a[2], b[2];
            for (int i = 0; i < 2; ++i)
                a[i] = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int j = 0; j < 2; ++j)
                b[j] = *(const h8*)&bs[(wn * 2 + j) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            unsigned int col = o0 + (wn * 2 + j) * 16 + (lane & 15);
            if (col >= m.rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int r = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (r < n) m.y[(size_t)r * m.rows + col] = acc[i][j][e];
            }
        }
}
#endif

template <int T>
__device__ void embed(const unsigned char* w, const unsigned int* ids, float* out, unsigned int n,
                      unsigned int hidden) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int per = hidden / 32;
    if (i >= n * per) return;
    unsigned int row = i / per, c = i % per;
    float v[32];
    chunk<T>(row_ptr<T>(w, ids[row], hidden), c, v);
    for (int l = 0; l < 32; ++l) out[(size_t)row * hidden + c * 32 + l] = v[l];
}

#if ZETNA_WMMA
#define GEMM_GROUP 4
template <int T>
struct Raw {
    uint4 v[2];
};
template <>
struct Raw<Q4_K> {
    uint4 h, v[2];
};
template <>
struct Raw<Q6_K> {
    uint4 l[2], v[2];
    unsigned short s, d;
};
struct __attribute__((packed, aligned(2))) U4 {
    uint4 v;
};

template <int T>
__device__ __forceinline__ void raw_load(const unsigned char* row, unsigned int c, Raw<T>& r) {
    const unsigned char* b = row + (size_t)(c / 8) * Layout<T>::B;
    unsigned int j = c % 8;
    if constexpr (T == Q4_K) {
        r.h = *(const uint4*)b;
        const uint4* q = (const uint4*)(b + 16 + 32 * (j / 2));
        r.v[0] = q[0];
        r.v[1] = q[1];
    } else if constexpr (T == Q6_K) {
        unsigned int half = j / 4, part = j % 4;
        const U4* l = (const U4*)(b + half * 64 + (part & 1) * 32);
        const U4* h = (const U4*)(b + 128 + half * 32);
        r.l[0] = l[0].v;
        r.l[1] = l[1].v;
        r.v[0] = h[0].v;
        r.v[1] = h[1].v;
        r.s = *(const unsigned short*)(b + 192 + half * 8 + 2 * part);
        r.d = *(const unsigned short*)(b + 208);
    }
}

template <int T>
__device__ __forceinline__ void raw_decode(const Raw<T>& r, unsigned int c, f16* dst) {
    unsigned int j = c % 8;
    unsigned int q[8] = {r.v[0].x, r.v[0].y, r.v[0].z, r.v[0].w,
                         r.v[1].x, r.v[1].y, r.v[1].z, r.v[1].w};
    if constexpr (T == Q4_K) {
        auto at = [&](unsigned int k) {
            unsigned int w = k < 4 ? r.h.y : k < 8 ? r.h.z : r.h.w;
            return (w >> (8 * (k % 4))) & 0xff;
        };
        float d = (float)f16_bits(r.h.x & 0xffff), dmin = (float)f16_bits(r.h.x >> 16), sc, m;
        if (j < 4) {
            sc = at(j) & 63;
            m = at(j + 4) & 63;
        } else {
            sc = (at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4);
            m = (at(j + 4) >> 4) | ((at(j) >> 6) << 4);
        }
        typedef _Float16 h2 __attribute__((ext_vector_type(2)));
        h2 a = (h2)(f16)(d * sc), o = (h2)(f16)(dmin * m), base = (h2)(f16)1024.f;
        int sh = (j & 1) * 4;
        for (int g = 0; g < 4; ++g) {
            unsigned int out[4];
            for (int k = 0; k < 2; ++k) {
                unsigned int n = (q[g * 2 + k] >> sh) & 0x0F0F0F0F;
                for (int p = 0; p < 2; ++p) {
                    unsigned int v = __builtin_amdgcn_perm(n, 0x64646464u, p ? 0x00070006u : 0x00050004u);
                    h2 x = __builtin_bit_cast(h2, v) - base;
                    out[k * 2 + p] = __builtin_bit_cast(unsigned int, x * a - o);
                }
            }
            *(uint4*)(dst + g * 8) = uint4{out[0], out[1], out[2], out[3]};
        }
    } else if constexpr (T == Q6_K) {
        unsigned int lw[8] = {r.l[0].x, r.l[0].y, r.l[0].z, r.l[0].w,
                              r.l[1].x, r.l[1].y, r.l[1].z, r.l[1].w};
        unsigned int part = j % 4;
        float d = (float)f16_bits(r.d);
        float s0 = d * (float)(signed char)(r.s & 0xff), s1 = d * (float)(signed char)(r.s >> 8);
        int ls = (part & 2) * 2, hs = 2 * part;
        for (int g = 0; g < 4; ++g) {
            h8 h;
            for (int e = 0; e < 8; ++e) {
                int l = g * 8 + e;
                int lo = (lw[l / 4] >> (8 * (l % 4) + ls)) & 0xF;
                int hi = (q[l / 4] >> (8 * (l % 4) + hs)) & 3;
                h[e] = (f16)((l < 16 ? s0 : s1) * (float)((lo | (hi << 4)) - 32));
            }
            *(h8*)(dst + g * 8) = h;
        }
    }
}

/// Slice `blockIdx.y` of `gridDim.y` equal slices of `cols`; slice 0 goes to
/// `y` and slice `s` to `part[s - 1]`.
template <int T>
__device__ void gemm_q(const unsigned char* w, const f16* x, float* y, float* part,
                       unsigned int n, unsigned int rows, unsigned int cols) {
    constexpr bool PRE = T == Q4_K || T == Q6_K;
    __shared__ f16 as[128][72];
    __shared__ f16 bs[128][72];
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int mt = (n + 127) / 128, nt = (rows + 127) / 128;
    unsigned int span = GEMM_GROUP * nt, first = blockIdx.x / span * GEMM_GROUP;
    unsigned int size = min(mt - first, (unsigned int)GEMM_GROUP), in = blockIdx.x % span;
    unsigned int m0 = (first + in % size) * 128, o0 = in / size * 128;
    unsigned int r = tid >> 1, k0 = (tid & 1) * 32;
    bool a_live = m0 + r < n;
    const h8* xa = (const h8*)(x + (size_t)min(m0 + r, n - 1) * cols + k0);
    const unsigned char* wr = row_ptr<T>(w, min(o0 + r, rows - 1), cols);
    h8 ra[4];
    Raw<T> rb;
    auto load = [&](unsigned int c) {
        for (int v = 0; v < 4; ++v) ra[v] = a_live ? xa[c / 8 + v] : h8{};
        if constexpr (PRE) raw_load<T>(wr, (c + k0) / 32, rb);
    };
    unsigned int span_k = cols / gridDim.y, kb = blockIdx.y * span_k, ke = kb + span_k;
    if (blockIdx.y > 0) y = part + (size_t)(blockIdx.y - 1) * n * rows;
    f8 acc[2][4] = {};
    load(kb);
    for (unsigned int c = kb; c < ke; c += 64) {
        for (int v = 0; v < 4; ++v) *(h8*)&as[r][k0 + v * 8] = ra[v];
        if constexpr (PRE) {
            raw_decode<T>(rb, (c + k0) / 32, &bs[r][k0]);
        } else {
            float v[32];
            chunk<T>(wr, (c + k0) / 32, v);
            for (int q = 0; q < 4; ++q) {
                h8 h;
                for (int e = 0; e < 8; ++e) h[e] = (f16)v[q * 8 + e];
                *(h8*)&bs[r][k0 + q * 8] = h;
            }
        }
        __syncthreads();
        if (c + 64 < ke) load(c + 64);
        for (int kk = 0; kk < 4; ++kk) {
            h8 a[2], b[4];
            for (int i = 0; i < 2; ++i)
                a[i] = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int j = 0; j < 4; ++j)
                b[j] = *(const h8*)&bs[(wn * 4 + j) * 16 + (lane & 15)][kk * 16 + (lane >> 4) * 8];
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 4; ++j) {
            unsigned int col = o0 + (wn * 4 + j) * 16 + (lane & 15);
            if (col >= rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int row = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (row < n) y[(size_t)row * rows + col] = acc[i][j][e];
            }
        }
}
#endif

#define ROWS2_W 1
#define ROWS4_W 4
#define ROWS8_W 4
#define ROWS16_W 2
#define GEMV_ROWS(NAME, T, R, W)                                                                  \
    extern "C" __global__ __launch_bounds__(256) void gemv_rows##R##_##NAME(                      \
        PICKED_ARGS, unsigned int n, unsigned int cols) {                                        \
        gemv_rows<T, R, W>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                       \
    }
#define PICKED_ARGS                                                                               \
    const unsigned char *w0, const unsigned char *w1, const unsigned char *w2, const float *x,    \
        float *y0, float *y1, float *y2, unsigned int r0, unsigned int r1, unsigned int r2
#if ZETNA_WMMA
#define WMMA_ENTRY(NAME, T)                                                                       \
    extern "C" __global__ __launch_bounds__(128) void gemm_wmma_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemm_wmma<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(128) void gemv_wmma_##NAME(PICKED_ARGS, unsigned int n, \
                                                                       unsigned int cols) {       \
        gemv_wmma<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                             \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemm_q_##NAME(                             \
        const unsigned char* w, const f16* x, float* y, float* part, unsigned int n,              \
        unsigned int rows, unsigned int cols) {                                                   \
        gemm_q<T>(w, x, y, part, n, rows, cols);                                                  \
    }
#else
#define WMMA_ENTRY(NAME, T)
#endif
#define MATMUL(NAME, T) MATMUL_BASE(NAME, T) WMMA_ENTRY(NAME, T)
#define MATMUL_BASE(NAME, T)                                                                      \
    extern "C" __global__ __launch_bounds__(256) void gemv_##NAME(PICKED_ARGS, unsigned int cols) { \
        gemv<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, cols);                                     \
    }                                                                                             \
    GEMV_ROWS(NAME, T, 2, ROWS2_W)                                                             \
    GEMV_ROWS(NAME, T, 4, ROWS4_W)                                                             \
    GEMV_ROWS(NAME, T, 8, ROWS8_W)                                                             \
    GEMV_ROWS(NAME, T, 16, ROWS16_W)                                                           \
    extern "C" __global__ __launch_bounds__(256) void gemv_silu_##NAME(                          \
        const unsigned char* w, const float* gate, const float* up, float* y, unsigned int rows,  \
        unsigned int cols) {                                                                      \
        gemv_silu<T>(w, gate, up, y, rows, cols);                                                 \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void gemm_##NAME(PICKED_ARGS, unsigned int n,    \
                                                                  unsigned int cols) {            \
        gemm<T>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);                                  \
    }                                                                                             \
    extern "C" __global__ __launch_bounds__(256) void embed_##NAME(                              \
        const unsigned char* w, const unsigned int* ids, float* out, unsigned int n,              \
        unsigned int hidden) {                                                                    \
        embed<T>(w, ids, out, n, hidden);                                                         \
    }
MATMUL_BASE(q8_0, Q8_0)

#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(128) void gemm_wmma_q8_0(
    const unsigned char* w0, const unsigned char* w1, const unsigned char* w2, const float* x,
    float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, unsigned int r2,
    unsigned int n, unsigned int cols) {
    __shared__ f16 as[64][40];
    __shared__ f16 bs[64][40];
    __shared__ float ds[64];
    Pick m = pick(w0, w1, w2, y0, y1, y2, r0, r1, r2, 64);
    unsigned int rows = m.rows;
    unsigned int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    unsigned int wm = wave >> 1, wn = wave & 1;
    unsigned int m0 = blockIdx.y * 64, o0 = m.block * 64;
    unsigned int blocks = cols / 32;
    unsigned int slot = tid >> 1, k0 = (tid & 1) * 16;
    f8 acc[2][2] = {};
    for (unsigned int b = 0; b < blocks; ++b) {
        if (m0 + slot < n) {
            const float* src = x + (size_t)(m0 + slot) * cols + b * 32 + k0;
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (f16)src[j];
        } else {
            for (int j = 0; j < 16; ++j) as[slot][k0 + j] = (f16)0.f;
        }
        if (o0 + slot < rows) {
            const unsigned char* blk = m.w + ((size_t)(o0 + slot) * blocks + b) * 34;
            if (k0 == 0) {
                unsigned short bits = (unsigned short)(blk[0] | (blk[1] << 8));
                ds[slot] = (float)f16_bits(bits);
            }
            const signed char* q = (const signed char*)(blk + 2);
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (f16)q[k0 + j];
        } else {
            if (k0 == 0) ds[slot] = 0.f;
            for (int j = 0; j < 16; ++j) bs[slot][k0 + j] = (f16)0.f;
        }
        __syncthreads();
        for (int i = 0; i < 2; ++i) {
            h8 a0 = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][(lane >> 4) * 8];
            h8 a1 = *(const h8*)&as[(wm * 2 + i) * 16 + (lane & 15)][16 + (lane >> 4) * 8];
            for (int j = 0; j < 2; ++j) {
                unsigned int o = (wn * 2 + j) * 16 + (lane & 15);
                h8 b0 = *(const h8*)&bs[o][(lane >> 4) * 8];
                h8 b1 = *(const h8*)&bs[o][16 + (lane >> 4) * 8];
                f8 t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, f8{});
                t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, t);
                acc[i][j] += ds[o] * t;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            unsigned int col = o0 + (wn * 2 + j) * 16 + (lane & 15);
            if (col >= rows) continue;
            for (int e = 0; e < 8; ++e) {
                unsigned int r = m0 + (wm * 2 + i) * 16 + (lane >> 4) * 8 + e;
                if (r < n) m.y[(size_t)r * rows + col] = acc[i][j][e];
            }
        }
}
#endif
#if ZETNA_WMMA
extern "C" __global__ __launch_bounds__(128) void gemv_wmma_q8_0(PICKED_ARGS, unsigned int n,
                                                                 unsigned int cols) {
    gemv_wmma<Q8_0>(w0, w1, w2, x, y0, y1, y2, r0, r1, r2, n, cols);
}
#endif
MATMUL(q5_0, Q5_0)
MATMUL(iq4_nl, IQ4_NL)
MATMUL(q4_k, Q4_K)
MATMUL(q5_k, Q5_K)
MATMUL(q6_k, Q6_K)
MATMUL(iq4_xs, IQ4_XS)
#define Q8_W 2
#define GEMV_Q8(NAME, T, R)                                                                       \
    extern "C" __global__ __launch_bounds__(256) void gemv_q8_##R##_##NAME(                       \
        const unsigned char* w0, const unsigned char* w1, const unsigned char* w2,               \
        const signed char* xq, float* y0, float* y1, float* y2, unsigned int r0, unsigned int r1, \
        unsigned int r2, unsigned int n, unsigned int cols) {                                     \
        gemv_q8<T, R, Q8_W>(w0, w1, w2, xq, y0, y1, y2, r0, r1, r2, n, cols);                     \
    }
#define Q8_ENTRY(NAME, T)                                                                         \
    GEMV_Q8(NAME, T, 1) GEMV_Q8(NAME, T, 2) GEMV_Q8(NAME, T, 4) GEMV_Q8(NAME, T, 8) GEMV_Q8(NAME, T, 16)
Q8_ENTRY(q8_0, Q8_0)
Q8_ENTRY(q5_0, Q5_0)
Q8_ENTRY(q4_k, Q4_K)
Q8_ENTRY(q6_k, Q6_K)
