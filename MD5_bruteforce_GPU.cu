#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <cuda_runtime.h>

#define LEFTROTATE(x, c) (((x) << (c)) | ((x) >> (32 - (c))))       // сдвигает биты x влево, отбрасывая c старших бит и перенося их в конец
#define MAX_PASS_LEN    31
#define BASE_LEN    62
#define THREADS_PER_BLOCK   256

__constant__ char charset[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";     // размещаем charset и len в спец конст памяти GPU, доступна только для чтения
__constant__ int charset_len = 62;                              // и позволяет читать 32 потокам сразу за один такт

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

__device__ __forceinline__ char digits_to_char(int d) {     // перевод индекса 0..61 в ASCII символ
    if (d < 26) return (char)('a' + d);
    d -= 26;
    if (d < 26) return (char)('A' + d);
    return (char)('0' + (d - 26));
}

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

__device__ int init_from_uint64(uint64_t val, int pass_len, int base, int *digits) {    // перевод val в СС с основанием base
    for (int i = pass_len - 1; i >= 0; i--) {
        digits[i] = (int)(val % (uint64_t)base);
        val /= (uint64_t)base;
    }
    return (val > 0) ? 1 : 0;
}

__device__ __forceinline__ int add_digit_arr(int *dst, const int *src, int pass_len, int base) {    // сложение двух 62-ричных чисел, выполняется на видеокарте и вставляется прямо в код
    int carry = 0;
    for (int i = pass_len - 1; i >= 0; i--) {
        int sum = dst[i] + src[i] + carry;
        if (sum >= base) {
            dst[i] = sum - base;
            carry = 1;
        }
        else {
            dst[i] = sum;
            carry = 0;
        }
    }

    return carry;
}

__global__ void brute(int pass_len, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int *found, char *res, uint64_t *checked) {    // функцию запускает CPU
                                                                                                                                    // но выполняет GPU

    __shared__ unsigned long long block_sum[THREADS_PER_BLOCK];

    uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;     // вычисляем tid потока через номер и размер блока и номер потока
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;       // общее число потоков в сетке, шаг сетки

    int digits[MAX_PASS_LEN + 1] = {0};
    int step_digits[MAX_PASS_LEN + 1] = {0};

    int valid = (init_from_uint64(tid, pass_len, BASE_LEN, digits) == 0);       // записываем число в 62-ричной системе по номеру потока и проверяем, что его номер не больше 62^L
    init_from_uint64(stride, pass_len, BASE_LEN, step_digits);                  // вычисляем длину прыжка

    uint64_t local_check = 0;

    if (valid) {        // если поток валидный
        uint8_t candidate[MAX_PASS_LEN + 1];  // чтобы не хранить млрды слов в памяти делаем слово, которое проверяет поток из его номера (переводим число в 62-ричную систему)
        candidate[pass_len] = '\0';
        const volatile int *v_found = (const volatile int*)found;       // volatile говорит чтобы компилятор не кэшировал значение, а каждый раз читал из памяти, так как его может поменять другой поток

        while (true) {      // сам перебор
            if ((local_check & 1023ULL) == 0 && *v_found) {     // проверяем found на каждом шаге, кратном 1024
                break;
            }

            for (int i = 0; i < pass_len; i++) {                        // переводим индекс 0..61 в символ
                candidate[i] = (uint8_t)digits_to_char(digits[i]);
            }

            uint32_t hash[4];
            md5(candidate, pass_len, hash);     // вычисляем md5
            local_check++;

            if (hash[0] == t0 && hash[1] == t1 && hash[2] == t2 && hash[3] == t3) {     // проверяем совпадение
                for (int i = 0; i <= pass_len; i++) {
                    res[i] = (char)candidate[i];
                }
                atomicExch(found, 1);               // атомарно записываем флаг
                break;
            }

            if (add_digit_arr(digits, step_digits, pass_len, BASE_LEN) != 0) {      // если не нашли, то прибавляем к текущ digits step_digits
                break;
            }
        }
    }

    block_sum[threadIdx.x] = (unsigned long long)local_check;       // каждый поток пишет в свою ячейку
    __syncthreads();                                                // и затем встречаются около барьера, все 256 потоков останавливаются и ждут пока последний не допишет

    if (threadIdx.x == 0) {             // только нулевой поток складывает все 256 значений в счетчик и делает atomicAdd в глоб переменную
        unsigned long long sum = 0ULL;
        for (int i = 0; i < blockDim.x; i++) {
            sum += block_sum[i];
        }
        atomicAdd((unsigned long long*)checked, sum);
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
865c0c0b4ab0e063e5caa3387c1a8741 - i        (1)
3985a65960e0fe993de0ccab3a12b2bd - Sl       (2)
70496ca1822660c5858b398a58f0aa2b - 8U2      (3)
52411a4f1e1a5388dfc05c990ab6d805 - 3xL8     (4)
894c30b9a67cb9e8e8eb7a8e4c62dc3a - Wn4R8    (5)
d26072cf2c1266cad38db851cb3ddbb1 - V5sDf2   (6)
*/

int main() {
    const char *target_hex = "d26072cf2c1266cad38db851cb3ddbb1";    // хэш, который  подбираем
    int pass_len = 6;

    if (pass_len <= 0 || pass_len > MAX_PASS_LEN) {
        printf("Invalid pass len\n");
        return 1;
    }

    uint32_t target[4];                 // формирование 4 32-битных слов
    parse_md5_hex(target_hex, target);

    int *found;
    char *res;
    uint64_t *checked;

    cudaMallocManaged(&found, sizeof(int));                 // объявление переменных в одну общую память и для CPU, и для GPU, чтобы по указателям
    cudaMallocManaged(&res, MAX_PASS_LEN + 1);                // видеокарта смогла передать процессору результат брутфорса
    cudaMallocManaged(&checked, sizeof(uint64_t));

    *found = 0;
    res[0] = '\0';
    *checked = 0;

    int threads = THREADS_PER_BLOCK;                        // кол-во потоков в одном блоке

    uint64_t total = 1;                                     // считаем сколько блоков нужно выделить, но не больше 65536
    for (int i = 0; i < pass_len; i++) 
        total *= BASE_LEN;   // 62^pass_len
    uint64_t needed_blocks = (total + threads - 1) / threads;
    int blocks = (int)(needed_blocks < 65536ULL ? needed_blocks : 65536ULL);

    clock_t start = clock();

    brute<<<blocks, threads>>>(             // запускаем брутфорс на видеокарте, передавая сколько блоков и потоков создать
        pass_len, target[0], target[1], target[2], target[3], found, res, checked
    );
    cudaDeviceSynchronize();            // важная строка, говорит процессору дождаться выполнения кода на видеокарте, а не сразу закончить с found = 0

    double time = (double)(clock() - start) / CLOCKS_PER_SEC;
    double speed = time > 0.0 ? ((double)(*checked) / time / 1e6) : 0.0;
    double checked_mil = (double)(*checked) / 1e6;
    printf("Found: %s, Checked: %.2f Mill, Time: %.4f sec, Speed: %.2f Million Hashes/s\n", *found ? res : "none", checked_mil, time, speed);
    
    cudaFree(found);        // освобождаем выделенную память
    cudaFree(res);
    cudaFree(checked);

    return 0;
}