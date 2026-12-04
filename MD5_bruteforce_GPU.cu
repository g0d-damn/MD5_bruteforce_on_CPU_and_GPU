#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#define LEFTROTATE(x, c) (((x) << (c)) | ((x) >> (32 - (c))))       // сдвигает биты x влево, отбрасывая c старших бит и перенося их в конец

__constant__ char charset[] = "abcdefghijklmnopqrstuvwxyz";     // размещаем charset и len в спец конст памяти GPU, доступна только для чтения
__constant__ int charset_len = 26;                              // и позволяет читать 32 потокам сразу за один такт

__constant__ uint32_t md5_s[64] = {                                  // сдвиги для каждого раунда (число с, жестко вшиты в алгоритм)
    7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,  7, 12, 17, 22,
    5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,  5,  9, 14, 20,
    4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,  4, 11, 16, 23,
    6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21,  6, 10, 15, 21
};

__constant__ uint32_t md5_k[64] = {                                                                 // константы, также жестко вшиты в код, но это не
    0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, // магические числа, а заранее посчитанные значения
    0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, // 2^32 * sin(i+1)
    0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
    0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
    0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
    0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
    0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
    0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391
};

__device__ void md5(const uint8_t *msg, int len, uint32_t out[4]) {     // функция вычисления хэша, может вызываться ТОЛЬКО из кода, выполняющегося на GPU
    uint32_t M[16] = {0};       // 16 32-битных слов (512 бит нулей)

    for (int i = 0; i < len; i++) {             // упаковка сообщения в 32-битные слова
        M[i >> 2] |= ((uint32_t)msg[i]) << ((i & 3) << 3);  // i >> 2 - /4, т.к. 4 буквы могут поместиться в одно слово
    }                                                       // и сдвигаем msg[i] на 0, 8, 16, 24 
    M[len >> 2] |= 0x80U << ((len & 3) << 3);           // также дописываем 1 со сдвигом на еще 8 бит
    M[14] = (uint32_t)(len * 8);                        // дописываем в 64 бита длину сообщения


    uint32_t a = 0x67452301, b = 0xefcdab89, c = 0x98badcfe, d = 0x10325476;        // начальные значения регистров от 0 до f в little-endian

    for (int i = 0; i < 64; i++) {      // основной алгоритм 64-х раундов перемешивания
        uint32_t f, g;
        if (i < 16) {                   // 1-й этап
            f = (b & c) | ((~b) & d);   // делаем операции над нелинейной битовой функцией f
            g = i;                      // а также на каждом этапе мы перебираем все 16 слов, но каждый раз делаем это псевдослучайными числами
        }
        else if (i < 32) {              // 2-й этап
            f = (d & b) | ((~d) & c);
            g = (5 * i + 1) & 15;
        }
        else if (i < 48) {              // 3-й этап
            f = b ^ c ^ d;
            g = (3 * i + 5) & 15;
        }
        else {                          // 4-й этап
            f = c ^ (b | (~d));
            g = (7 * i) & 15;
        }

        uint32_t temp = d;     // сдвигаем регистры по кругу и считаем новый регистр b
        d = c;
        c = b;
        b = b + LEFTROTATE((a + f + md5_k[i] + M[g]), md5_s[i]);
        a = temp;
    }

    // итоговый хэш (складываем конечные и начальные значения регистров, не позволяя расшифровать сообщение просто прокрутив 64 раунда обратно)
    out[0] = 0x67452301 + a;
    out[1] = 0xefcdab89 + b;
    out[2] = 0x98badcfe + c;
    out[3] = 0x10325476 + d;
}

__global__ void brute(int pass_len, uint64_t total, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int *found, char *res) {    // функцию запускает CPU
                                                                                                                                    // но выполняет GPU
    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;     // вычисляем tid потока через номер и размер блока и номер потока

    if (tid >= total || *found) {       // если номер потока больше, чем количество комбинаций или какой то поток уже нашел пароль - завершаем работу
        return;
    }

    uint8_t candidate[32];  // чтобы не хранить млрды слов в памяти делаем слово, которое проверяет поток из его номера (переводим число в 26-ричную систему)
    uint64_t idx = tid;
    for (int i = pass_len - 1; i >= 0; i--) {
        candidate[i] = (uint8_t)charset[idx % charset_len];
        idx /= charset_len;
    }
    candidate[pass_len] = '\0';

    uint32_t hash[4];
    md5(candidate, pass_len, hash);     // вычисляем md5

    if (hash[0] == t0 && hash[1] == t1 && hash[2] == t2 && hash[3] == t3) {     // проверяем совпадение
        *found = 1;
        for (int i = 0; i <= pass_len; i++) {
            res[i] = (char)candidate[i];
        }
    }
}

void parse_md5_hex(const char *hex, uint32_t target[4]) {       // перевод MD5 хэша в 4 числа по 32 бита
    for (int w = 0; w < 4; w++) {           // цикл по 4 32-битным словам
        uint32_t value = 0;
        for (int b = 0; b < 4; b++) {           // цикл по байтам (4 байта в слове)
            unsigned int byte_value;
            sscanf(hex + (w * 8) + (b * 2), "%2x", &byte_value);    // w * 8 - смещение по байтам, b * 2 - смещение по уже считанным двойкам 
            value |= ((uint32_t)byte_value) << (b * 8);     // записываем считанный байт в 32-битное число
        }
        target[w] = value;
    }
}

/*
MD5 hashes:
d95679752134a2d9eb61dbd7b91c4bcc - o        (1)
7fa3b767c460b54a2be4d49030b349c7 - no       (2)
ebd556e6dfc99dbed29675ce1c6c68e5 - sun      (3)
07cc694b9b3fc636710fa08b6922c42b - time     (4)
7d793037a0760186574b0282f2f435e7 - world    (5)
405aaff66082ffe7231d7c1f79926c17 - nature   (6)
5456fc54c74a297ce994998c2873b370 - picture  (7)
5494af1f14a8c19939968c3e9e2d4f79 - question (8)
*/

int main() {
    const char *target_hex = "5494af1f14a8c19939968c3e9e2d4f79";    // хэш, который  подбираем
    int pass_len = 8;

    uint64_t total = 1;                     // количество вариантов (26 букв в степени длины)
    for (int i = 0; i < pass_len; i++) {
        total *= 26;
    }

    uint32_t target[4];                 // формирование 4 32-битных слов
    parse_md5_hex(target_hex, target);

    int *found;
    char *res;
    cudaMallocManaged(&found, sizeof(int));     // объявление переменных в одну общую память и для CPU, и для GPU, чтобы по указателям
    cudaMallocManaged(&res, 32);                // видеокарта смогла передать процессору результат брутфорса
    *found = 0;

    int threads = 256;                                      // задачем кол-во потоков в одном блоке
    int blocks = (int)((total + threads - 1) / threads);    // вычисляем кол-во блоков, чтобы перебрать все варианты

    clock_t start = clock();

    brute<<<blocks, threads>>>(             // запускаем брутфорс на видеокарте, передавая сколько блоков и потоков создать
        pass_len, total, target[0], target[1], target[2], target[3], found, res
    );

    cudaDeviceSynchronize();            // важная строка, говорит процессору дождаться выполнения кода на видеокарте, а не сразу закончить с found = 0

    double time = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("Found: %s, Time: %.4f sec, Speed: %.2f Million Hashes/s\n", *found ? res : "none", time, time > 0 ? (total / time / 1e6) : 0.0);
    
    cudaFree(found);        // освобождаем выделенную память
    cudaFree(res);
    return 0;
}