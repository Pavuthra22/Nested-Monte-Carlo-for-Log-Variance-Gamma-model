// Deux benchmarks CUDA : reduction et chargement des parametres.
// Reprend le Monte Carlo de bench_q2_repetitions.cu.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "vg.h"

#define NB_PARAM 100000
#define NB_BENCH 10000
#define THREADS 256
#define Z95 1.96
#define REPETITIONS 30

// Plusieurs charges pour voir si le cout de l'optimisation est visible.
static const int P_LIST[] = {1, 16, 128, 512};

#define CUDA_CHECK(call) do {                                             \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        fprintf(stderr, "Erreur CUDA : %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE);                                               \
    }                                                                     \
} while (0)

__global__ void vg_nested_mc(unsigned long long seed, int paths_per_thread,
                             float *par, float *price, float *ci,
                             int mode_reduction, int mode_memoire)
{
    // Parametres communs aux threads du bloc.
    __shared__ float params[5];
    // Taille fixee au lancement : 256 valeurs ou 8 valeurs par somme.
    extern __shared__ double sum[];
    int taille = (mode_reduction == 0) ? THREADS : THREADS / 32;
    double *sum2 = sum + taille;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    float T, K, kappa, theta, sigma;
    int base = 5 * blockIdx.x;

    if (mode_memoire == 0) {
        // Methode Q2 : seul le thread 0 charge les cinq parametres.
        if (tid == 0) {
            for (int c = 0; c < 5; c++)
                params[c] = par[base + c];
        }
        __syncthreads(); // attendre avant de lire la shared
        T = params[0]; K = params[1]; kappa = params[2];
        theta = params[3]; sigma = params[4];
    } else {
        // Chaque thread lit les memes cinq adresses globales.
        // Pas de barriere de bloc pour ce chargement.
        T = par[base]; K = par[base + 1]; kappa = par[base + 2];
        theta = par[base + 3]; sigma = par[base + 4];
    }

    // Correction martingale du prix de l'actif.
    float w = logf(1.0f - theta * kappa - 0.5f * kappa * sigma * sigma) / kappa;

    // Chaque thread simule paths_per_thread trajectoires.
    curandState state;
    curand_init(seed, idx, 0, &state);

    // On simule directement a l'echeance T.
    const float times[1] = {T};
    float X[1];
    float local_sum = 0.0f;
    float local_sum2 = 0.0f;

    for (int p = 0; p < paths_per_thread; p++) {
        vg_path(sigma, theta, kappa, times, 1, X, &state);
        float Y = expf(w * T + X[0]);
        float payoff = fmaxf(Y - K, 0.0f);

        local_sum += payoff;
        local_sum2 += payoff * payoff;
    }

    if (mode_reduction == 0) {
        // Reduction classique de la Q2 : 256 sommes en shared.
        sum[tid] = (double)local_sum;
        sum2[tid] = (double)local_sum2;
        __syncthreads();
        int i = blockDim.x / 2;
        while (i != 0) {
            if (tid < i) {
                sum[tid] += sum[tid + i];
                sum2[tid] += sum2[tid + i];
            }
            __syncthreads();
            i /= 2;
        }
    } else {
        // Methode du cours : reduction dans chaque warp via les registres.
        int lane = tid % 32;
        double s = local_sum, s2 = local_sum2;
        int i = 16;
        while (i != 0) {
            s += __shfl_down_sync(0xffffffff, s, i, 32);
            s2 += __shfl_down_sync(0xffffffff, s2, i, 32);
            i /= 2;
        }
        // Le premier thread de chaque warp ecrit sa somme en shared.
        if (lane == 0) {
            sum[tid / 32] = s;
            sum2[tid / 32] = s2;
        }
        __syncthreads();
        // Reduction classique des 8 sommes de warp : 4, 2, 1.
        i = blockDim.x / (2 * 32);
        while (i != 0) {
            if (tid < i) {
                sum[tid] += sum[tid + i];
                sum2[tid] += sum2[tid + i];
            }
            __syncthreads();
            i /= 2;
        }
    }

    // Un thread termine le calcul du prix et de l'intervalle de confiance.
    if (tid == 0) {
        double n = (double)THREADS * paths_per_thread;
        double mean = sum[0] / n;
        double var = (sum2[0] / n - mean * mean) * n / (n - 1.0);
        if (var < 0.0)
            var = 0.0;

        price[blockIdx.x] = (float)mean;
        ci[blockIdx.x] = (float)(Z95 * sqrt(var / n));
    }
}

// Lecture des cinq parametres de chaque ligne du CSV.
int lire_csv(const char *nom, float *par, int max)
{

    FILE *f = fopen(nom, "r");
    if (!f){
        return -1;
    }

    char ligne[256];
    fgets(ligne, sizeof(ligne), f); // ignore l'en-tete

    int n = 0;
    while (n < max && fgets(ligne, sizeof(ligne), f)) {
        if (sscanf(ligne, "%*d,%*d,%*d,%f,%f,%f,%f,%f",
                   &par[5 * n], &par[5 * n + 1], &par[5 * n + 2],
                   &par[5 * n + 3], &par[5 * n + 4]) != 5)
            break;
        n++;
    }
    fclose(f);
    return n;
}

// Lance le kernel sur nb blocs et renvoie le temps GPU en ms.
float lancer(unsigned long long seed, int P, float *d_par,
             float *d_price, float *d_ci, int nb,
             int mode_reduction, int mode_memoire)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    // Deux tableaux de double : 4096 octets (classique), 128 (shuffle).
    size_t shared = 2 * ((mode_reduction == 0) ? THREADS : THREADS / 32)
                    * sizeof(double);
    vg_nested_mc<<<nb, THREADS, shared>>>(seed, P, d_par, d_price, d_ci,
                                         mode_reduction, mode_memoire);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

// Un test compare deux methodes, en ne changeant qu'un seul mode.
void tester(FILE *f, int test, float *d_par, float *d_price, float *d_ci,
            int nb, float *prix0, float *ci0, float *prix1, float *ci1)
{
    const unsigned long long seed = 1234ULL;
    const char *nom = test == 0 ? "reduction" : "memoire";

    for (int P : P_LIST) {
        // Methode de reference : reduction classique et parametres en shared.
        // Methode alternative : shuffle OU lecture directe, jamais les deux.
        int red = (test == 0) ? 1 : 0;
        int mem = (test == 1) ? 1 : 0;

        // Echauffement des deux configurations, hors mesures.
        lancer(seed, P, d_par, d_price, d_ci, nb, 0, 0);
        lancer(seed, P, d_par, d_price, d_ci, nb, red, mem);

        float temps0[REPETITIONS], temps1[REPETITIONS];
        double total0 = 0.0, total1 = 0.0;
        for (int r = 0; r < REPETITIONS; r++) {
            // Alterner l'ordre pour limiter l'effet de la chauffe du GPU.
            if (r % 2 == 0) {
                temps0[r] = lancer(seed, P, d_par, d_price, d_ci, nb, 0, 0);
                temps1[r] = lancer(seed, P, d_par, d_price, d_ci, nb, red, mem);
            } else {
                temps1[r] = lancer(seed, P, d_par, d_price, d_ci, nb, red, mem);
                temps0[r] = lancer(seed, P, d_par, d_price, d_ci, nb, 0, 0);
            }
            total0 += temps0[r];
            total1 += temps1[r];
        }

        // Verification numerique hors chronometrage : memes tirages aleatoires.
        lancer(seed, P, d_par, d_price, d_ci, nb, 0, 0);
        CUDA_CHECK(cudaMemcpy(prix0, d_price, nb * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ci0, d_ci, nb * sizeof(float), cudaMemcpyDeviceToHost));
        lancer(seed, P, d_par, d_price, d_ci, nb, red, mem);
        CUDA_CHECK(cudaMemcpy(prix1, d_price, nb * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ci1, d_ci, nb * sizeof(float), cudaMemcpyDeviceToHost));
        double diff = 0.0, diff_ci = 0.0;
        int invalides = 0;
        for (int b = 0; b < nb; b++) {
            if (!std::isfinite(prix0[b]) || !std::isfinite(prix1[b]) ||
                !std::isfinite(ci0[b]) || !std::isfinite(ci1[b])) {
                invalides++;
                continue;
            }
            diff = fmax(diff, fabs((double)prix0[b] - prix1[b]));
            diff_ci = fmax(diff_ci, fabs((double)ci0[b] - ci1[b]));
        }
        double N = (double)nb * THREADS * P;
        for (int r = 0; r < REPETITIONS; r++) {
            // Les temps individuels permettront de tracer des barres d'erreur.
            fprintf(f, "%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%d\n",
                    nom, nb, P, r+1, 0, 0, temps0[r], N / (1000.0 * temps0[r]),
                    0.0, 0.0, invalides);
            fprintf(f, "%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%d\n",
                    nom, nb, P, r+1, red, mem, temps1[r], N / (1000.0 * temps1[r]),
                    diff, diff_ci, invalides);
        }
        printf("%s | P=%d | reference %.3f ms | alternative %.3f ms | gain x%.3f | ecart prix %.3g | ecart CI %.3g | invalides %d\n",
               nom, P, total0/REPETITIONS, total1/REPETITIONS,
               total0/total1, diff, diff_ci, invalides);
        fflush(f);
    }
}

int main()
{
    // Meme lecture CSV que la Q2 ; on utilise les 10000 premieres lignes.
    float *h_par = (float *)malloc(5 * NB_PARAM * sizeof(float));
    if (!h_par) return EXIT_FAILURE;
    int n = lire_csv("../data/entree.csv", h_par, NB_PARAM);
    if (n <= 0) {
        fprintf(stderr, "Impossible de lire entree.csv\n");
        free(h_par);
        return EXIT_FAILURE;
    }
    int nb = (n < NB_BENCH) ? n : NB_BENCH;
    float *prix0 = (float *)malloc(nb * sizeof(float));
    float *prix1 = (float *)malloc(nb * sizeof(float));
    float *ci0 = (float *)malloc(nb * sizeof(float));
    float *ci1 = (float *)malloc(nb * sizeof(float));
    if (!prix0 || !prix1 || !ci0 || !ci1) {
        free(h_par); free(prix0); free(prix1); free(ci0); free(ci1);
        return EXIT_FAILURE;
    }
    // Allocations et transfert effectues une seule fois, hors chronometrage.
    float *d_par, *d_price, *d_ci;
    CUDA_CHECK(cudaMalloc(&d_par, 5 * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_price, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ci, nb * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_par, h_par, 5 * nb * sizeof(float), cudaMemcpyHostToDevice));

    FILE *f = fopen("../data/bench_optimisations.csv", "w");
    int statut = f ? EXIT_SUCCESS : EXIT_FAILURE;
    if (!f) {
        fprintf(stderr, "Impossible d'ouvrir bench_optimisations.csv\n");
    } else {
        fprintf(f, "test,n_param,paths_per_thread,repetition,mode_reduction,mode_memoire,temps_ms,Mtraj_par_s,ecart_max_prix,ecart_max_ci,n_invalides\n");
        tester(f, 0, d_par, d_price, d_ci, nb, prix0, ci0, prix1, ci1);
        tester(f, 1, d_par, d_price, d_ci, nb, prix0, ci0, prix1, ci1);
        fclose(f);
        printf("Resultats dans ../data/bench_optimisations.csv\n");
    }
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_price));
    CUDA_CHECK(cudaFree(d_ci));
    free(h_par); free(prix0); free(prix1); free(ci0); free(ci1);
    return statut;
}
