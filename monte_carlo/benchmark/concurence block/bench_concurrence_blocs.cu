// Benchmark : taille des blocs et nombre de blocs lances.
// Un bloc par prix, 32768 trajectoires par prix dans tous les cas.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "vg.h"

#define NB_PARAM 100000
#define N_PATHS 32768
#define Z95 1.96

#define NB_BENCH 10000     // nombre de lignes du CSV utilisees pour le benchmark
#define REPETITIONS 30    // nombre de mesures de temps par configuration

#define CUDA_CHECK(call) do {                                             \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        fprintf(stderr, "Erreur CUDA : %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE);                                               \
    }                                                                     \
} while (0)


__global__ void vg_nested_mc(unsigned long long seed, int paths_per_thread,
                             float *par, float *price, float *ci)
{
    // Parametres communs aux threads du bloc.
    __shared__ float params[5];
    // Deux tableaux dimensionnes selon le nombre de threads du bloc.
    extern __shared__ double sum[];
    double *sum2 = sum + blockDim.x;

    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Chaque bloc lit sa ligne du fichier d'entree.
    if (tid == 0) {
        for (int c = 0; c < 5; c++)
            params[c] = par[5 * blockIdx.x + c];
    }
    __syncthreads();

    float T     = params[0];
    float K     = params[1];
    float kappa = params[2];
    float theta = params[3];
    float sigma = params[4];

    // Correction martingale du prix de l'actif.
    float w = logf(1.0f - theta * kappa - 0.5f * kappa * sigma * sigma) / kappa;
    float wT = w * T;

    // Chaque thread simule paths_per_thread trajectoires.
    curandState state;
    curand_init(seed, idx, 0, &state);

    // On simule directement a l'echeance T.
    const float times[1] = {T};
    float X[1];
    double local_sum = 0.0;
    double local_sum2 = 0.0;

    for (int p = 0; p < paths_per_thread; p++) {
        vg_path(sigma, theta, kappa, times, 1, X, &state);
        float Y = expf(wT + X[0]);
        float payoff = fmaxf(Y - K, 0.0f);

        local_sum += payoff;
        local_sum2 += (double)payoff * payoff;
    }

    // Reduction des deux sommes en memoire partagee.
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

    // Un thread termine le calcul du prix et de l'intervalle de confiance.
    if (tid == 0) {
        double n = (double)blockDim.x * paths_per_thread;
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
             float *d_price, float *d_ci, int nb, int threads)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    vg_nested_mc<<<nb, threads, 2 * threads * sizeof(double)>>>(seed, P, d_par, d_price, d_ci);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

int main()
{
    const unsigned long long seed = 1234ULL;
    const int tailles[] = {32, 64, 128, 256, 512, 1024};
    const int grilles[] = {1, 16, 64, 256, 1024, 10000};
    float *h_par = (float *)malloc(5 * NB_PARAM * sizeof(float));
    if (!h_par) return EXIT_FAILURE;
    int n = lire_csv("../data/entree.csv", h_par, NB_PARAM);
    if (n <= 0) { fprintf(stderr, "Erreur lecture CSV\n"); free(h_par); return EXIT_FAILURE; }
    int nb = n < NB_BENCH ? n : NB_BENCH;

    float *d_par, *d_price, *d_ci;
    CUDA_CHECK(cudaMalloc(&d_par, 5 * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_price, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ci, nb * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_par, h_par, 5 * nb * sizeof(float), cudaMemcpyHostToDevice));

    // Les ressources du kernel peuvent limiter la taille maximale des blocs.
    cudaFuncAttributes attr;
    CUDA_CHECK(cudaFuncGetAttributes(&attr, vg_nested_mc));
    int dev;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("GPU : %s | %d SM | %d threads max/SM\n",
           prop.name, prop.multiProcessorCount, prop.maxThreadsPerMultiProcessor);
    FILE *f = fopen("../data/bench_concurrence_blocs.csv", "w");
    if (!f) { fprintf(stderr, "Erreur fichier de sortie\n"); CUDA_CHECK(cudaFree(d_par)); CUDA_CHECK(cudaFree(d_price)); CUDA_CHECK(cudaFree(d_ci)); free(h_par); return EXIT_FAILURE; }
    fprintf(f, "threads,paths_per_thread,n_blocs,n_paths,repetition,temps_ms,Mtraj_par_s,blocs_par_SM,occupation_theorique,n_SM,capacite_blocs_GPU,vagues_theoriques,registres_par_thread,shared_octets_par_bloc\n");

    for (int threads : tailles) {
        // Un bloc par prix : le produit threads * P reste constant.
        int P = N_PATHS / threads;
        size_t shared = 2 * threads * sizeof(double);
        if (threads > attr.maxThreadsPerBlock || threads > prop.maxThreadsPerBlock) {
            printf("%d threads : configuration non supportee par ce kernel\n", threads);
            continue;
        }
        // Estimation du nombre maximal de blocs residents sur un SM.
        int blocs;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocs, vg_nested_mc, threads, shared));
        if (blocs == 0) { printf("%d threads : ressources insuffisantes\n", threads); continue; }
        double occupation = 100.0 * blocs * threads / prop.maxThreadsPerMultiProcessor;

        // Capacite maximale de blocs residents sur tout le GPU.
        // Ce n'est pas une mesure de la concurrence effectivement observee.
        int capacite = blocs * prop.multiProcessorCount;

        for (int grille : grilles) {
            // Les memes premieres lignes du CSV pour toutes les tailles de bloc.
            if (grille > nb) continue;

            // Nombre minimal de vagues si les blocs avaient la meme duree
            // et si toutes les places disponibles etaient utilisees.
            int vagues = (grille + capacite - 1) / capacite;

            // Echauffement hors chronometrage pour chaque configuration.
            lancer(seed, P, d_par, d_price, d_ci, grille, threads);
            double total = 0.0;

            for (int r = 0; r < REPETITIONS; r++) {
                float ms = lancer(seed, P, d_par, d_price, d_ci, grille, threads);
                double debit = (double)grille * N_PATHS / (ms * 1000.0);
                fprintf(f, "%d,%d,%d,%d,%d,%.9g,%.9g,%d,%.6f,%d,%d,%d,%d,%zu\n",
                        threads, P, grille, N_PATHS, r+1, ms, debit, blocs,
                        occupation, prop.multiProcessorCount, capacite, vagues,
                        attr.numRegs, shared + attr.sharedSizeBytes);
                total += ms;
            }
            fflush(f);
            printf("%4d threads | %5d blocs | %4d traj/thread | %.3f ms | "
                   "%d blocs/SM | capacite GPU %d blocs | %d vagues estimees\n",
                   threads, grille, P, total/REPETITIONS, blocs, capacite, vagues);
        }
    }
    fclose(f);
    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_price));
    CUDA_CHECK(cudaFree(d_ci));
    free(h_par);
    return 0;
}
