// Benchmark de la Question 2 - Simulation Monte Carlo du modele Variance Gamma
// Meme kernel que la Q2, seul PATHS_PER_THREAD devient un parametre d'execution.
//
// Trois etudes :
//   1. Performance : temps et debit en fonction du nombre de trajectoires par thread
//   2. Statistique : evolution de l'erreur standard avec le nombre de trajectoires
//   3. Validation  : (a) test de martingale (K = 0 => prix = 1)
//                    (b) comparaison avec un Monte Carlo CPU independant

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include "vg.h"

#define NB_PARAM 100000
#define THREADS 256
#define Z95 1.96

#define NB_BENCH 10000     // nombre de lignes du CSV utilisees pour le benchmark
#define NB_VALID 10        // nombre de lignes comparees au MC CPU
#define N_CPU 4000000      // nombre de trajectoires du MC CPU
#define REPETITIONS 30    // nombre de mesures de temps par configuration
#define N_SEEDS 100        // nombre de graines pour l'ecart-type empirique
#define PATHS_VALID 128    // PATHS_PER_THREAD utilise pour la validation

#define CUDA_CHECK(call) do {                                             \
    cudaError_t err = (call);                                             \
    if (err != cudaSuccess) {                                             \
        fprintf(stderr, "Erreur CUDA : %s\n", cudaGetErrorString(err)); \
        exit(EXIT_FAILURE);                                               \
    }                                                                     \
} while (0)

// Valeurs de PATHS_PER_THREAD testees.
static const int P_LIST[] = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512};
#define NB_P (int)(sizeof(P_LIST) / sizeof(P_LIST[0]))

__global__ void vg_nested_mc(unsigned long long seed, int paths_per_thread,
                             float *par, float *price, float *ci)
{
    // Parametres communs aux threads du bloc.
    __shared__ float params[5];
    __shared__ double sum[THREADS];
    __shared__ double sum2[THREADS];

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
             float *d_price, float *d_ci, int nb)
{
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    vg_nested_mc<<<nb, THREADS>>>(seed, P, d_par, d_price, d_ci);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}

// Monte Carlo CPU independant : X_T = theta*G + sigma*sqrt(G)*Z,
// avec G ~ Gamma(T/kappa, kappa) et Z ~ N(0,1) (autre generateur, autre code).
void mc_cpu(double T, double K, double kappa, double theta, double sigma,
            int N, double *price, double *ci)
{
    std::mt19937_64 rng(42);
    std::gamma_distribution<double> gam(T / kappa, kappa);
    std::normal_distribution<double> nor(0.0, 1.0);

    double w = log(1.0 - theta * kappa - 0.5 * kappa * sigma * sigma) / kappa;
    double s = 0.0, s2 = 0.0;
    for (int p = 0; p < N; p++) {
        double G = gam(rng);
        double X = theta * G + sigma * sqrt(G) * nor(rng);
        double payoff = fmax(exp(w * T + X) - K, 0.0);
        s += payoff;
        s2 += payoff * payoff;
    }
    double mean = s / N;
    double var = (s2 / N - mean * mean) * N / (N - 1.0);
    *price = mean;
    *ci = Z95 * sqrt(var / N);
}

int main()
{

    const unsigned long long seed = 1234ULL;

    // Allocation des donnees cote CPU.
    float *h_par = (float *)malloc(5 * NB_PARAM * sizeof(float));
    float *h_price = (float *)malloc(NB_PARAM * sizeof(float));
    float *h_ci = (float *)malloc(NB_PARAM * sizeof(float));
    if (!h_par || !h_price || !h_ci) {
        fprintf(stderr, "Erreur allocation CPU\n");
        free(h_par);
        free(h_price);
        free(h_ci);
        return EXIT_FAILURE;
    }

    // Lecture des parametres.
    int n = lire_csv("../data/entree.csv", h_par, NB_PARAM);
    if (n <= 0) {
        fprintf(stderr, "Impossible de lire entree.csv\n");
        return EXIT_FAILURE;
    }
    int nb = (n < NB_BENCH) ? n : NB_BENCH;

    // Allocation des tableaux sur le GPU.
    float *d_par, *d_price, *d_ci;
    CUDA_CHECK(cudaMalloc(&d_par, 5 * nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_price, nb * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ci, nb * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_par, h_par, 5 * nb * sizeof(float), cudaMemcpyHostToDevice));

    // Echauffement du GPU (evite de fausser la premiere mesure).
    lancer(seed, 128, d_par, d_price, d_ci, nb);

    // ------------------------------------------------------------------
    // 1 et 2. Performance et analyse statistique selon PATHS_PER_THREAD
    // ------------------------------------------------------------------
    FILE *fp = fopen("../data/bench_perf.csv", "w");
    FILE *fc = fopen("../data/bench_convergence.csv", "w");
    if (!fp || !fc) {
        fprintf(stderr, "Impossible d'ouvrir les fichiers de sortie\n");
        return EXIT_FAILURE;
    }
    fprintf(fp, "paths_per_thread,paths_par_ligne,repetition,temps_ms,Mtraj_par_s\n");
    fprintf(fc, "paths_per_thread,N,prix_ligne0,ci_ligne0,ci_moyen,ci_moyen_x_sqrtN,"
                "std_empirique_ligne0,std_theorique_ligne0\n");

    printf("%-6s %-10s %-10s %-12s\n", "P", "N/ligne", "ms", "Mtraj/s");

    for (int k = 0; k < NB_P; k++) {
        int P = P_LIST[k];
        double N = (double)THREADS * P;

        // Mesures du temps sur les memes nb lignes et avec la meme seed.
        double somme_ms = 0.0;
        for (int r = 0; r < REPETITIONS; r++) {
            float temps = lancer(seed, P, d_par, d_price, d_ci, nb);
            double debit_r = N * nb / (temps * 1e-3) / 1e6;
            fprintf(fp, "%d,%.0f,%d,%.6f,%.6f\n", P, N, r + 1, temps, debit_r);
            somme_ms += temps;
        }
        double ms = somme_ms / REPETITIONS;
        double debit = N * nb / (ms * 1e-3) / 1e6;

        CUDA_CHECK(cudaMemcpy(h_price, d_price, nb * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ci, d_ci, nb * sizeof(float), cudaMemcpyDeviceToHost));

        // Demi-largeur moyenne de l'intervalle de confiance : doit decroitre en 1/sqrt(N).
        double ci_moy = 0.0;
        for (int b = 0; b < nb; b++)
            ci_moy += h_ci[b];
        ci_moy /= nb;

        // Ecart-type empirique du prix de la ligne 0 sur N_SEEDS graines differentes
        // (nb = 1 : un seul bloc, donc tres rapide).
        double m = 0.0, m2 = 0.0, ci0_moy = 0.0;
        float p0, c0;
        for (int s = 0; s < N_SEEDS; s++) {
            lancer(seed + 1000 + s, P, d_par, d_price, d_ci, 1);
            CUDA_CHECK(cudaMemcpy(&p0, d_price, sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&c0, d_ci, sizeof(float), cudaMemcpyDeviceToHost));
            m += p0;
            m2 += (double)p0 * p0;
            ci0_moy += c0;
        }
        m /= N_SEEDS;
        double std_emp = sqrt((m2 / N_SEEDS - m * m) * N_SEEDS / (N_SEEDS - 1.0));
        double std_th = ci0_moy / N_SEEDS / Z95;

        fprintf(fc, "%d,%.0f,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",
                P, N, h_price[0], h_ci[0], ci_moy, ci_moy * sqrt(N), std_emp, std_th);
        printf("%-6d %-10.0f %-10.2f %-12.1f\n", P, N, ms, debit);
    }
    fclose(fp);
    fclose(fc);

    // ------------------------------------------------------------------
    // 3a. Validation : test de martingale. Avec K = 0, le prix vaut E[Y] = 1.
    // ------------------------------------------------------------------
    float *h_par0 = (float *)malloc(5 * nb * sizeof(float));
    for (int b = 0; b < nb; b++) {
        for (int c = 0; c < 5; c++)
            h_par0[5 * b + c] = h_par[5 * b + c];
        h_par0[5 * b + 1] = 0.0f; // K = 0
    }
    float *d_par0;
    CUDA_CHECK(cudaMalloc(&d_par0, 5 * nb * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_par0, h_par0, 5 * nb * sizeof(float), cudaMemcpyHostToDevice));

    lancer(seed, PATHS_VALID, d_par0, d_price, d_ci, nb);
    CUDA_CHECK(cudaMemcpy(h_price, d_price, nb * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ci, d_ci, nb * sizeof(float), cudaMemcpyDeviceToHost));

    int ok = 0;
    for (int b = 0; b < nb; b++)
        if (fabs(h_price[b] - 1.0) <= h_ci[b])
            ok++;
    printf("\nTest martingale (K=0) : 1 dans l'IC a 95%% pour %d / %d lignes (%.1f%%, attendu ~95%%)\n",
           ok, nb, 100.0 * ok / nb);

    // ------------------------------------------------------------------
    // 3b. Validation : comparaison avec un Monte Carlo CPU independant.
    // ------------------------------------------------------------------
    lancer(seed, PATHS_VALID, d_par, d_price, d_ci, NB_VALID);
    CUDA_CHECK(cudaMemcpy(h_price, d_price, NB_VALID * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ci, d_ci, NB_VALID * sizeof(float), cudaMemcpyDeviceToHost));

    FILE *fv = fopen("../data/bench_validation.csv", "w");
    if (!fv) {
        fprintf(stderr, "Impossible d'ouvrir bench_validation.csv\n");
        return EXIT_FAILURE;
    }
    fprintf(fv, "T,K,kappa,theta,sigma,prix_gpu,ci_gpu,prix_cpu,ci_cpu,z\n");

    printf("\nValidation GPU vs MC CPU (%d trajectoires CPU)\n", N_CPU);
    int nb_ok = 0;
    for (int b = 0; b < NB_VALID; b++) {
        double pc, cc;
        mc_cpu(h_par[5 * b], h_par[5 * b + 1], h_par[5 * b + 2],
               h_par[5 * b + 3], h_par[5 * b + 4], N_CPU, &pc, &cc);

        // Ecart normalise : difference / ecart-type de la difference.
        double sg = h_ci[b] / Z95, sc = cc / Z95;
        double z = (h_price[b] - pc) / sqrt(sg * sg + sc * sc);
        if (fabs(z) < Z95)
            nb_ok++;

        fprintf(fv, "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.4f\n",
                h_par[5 * b], h_par[5 * b + 1], h_par[5 * b + 2],
                h_par[5 * b + 3], h_par[5 * b + 4],
                h_price[b], h_ci[b], pc, cc, z);
        printf("ligne %d : GPU %.6f +/- %.6f | CPU %.6f +/- %.6f | z = %+.2f\n",
               b, h_price[b], h_ci[b], pc, cc, z);
    }
    fclose(fv);
    printf("%d / %d lignes avec |z| < 1.96\n", nb_ok, NB_VALID);

    CUDA_CHECK(cudaFree(d_par));
    CUDA_CHECK(cudaFree(d_par0));
    CUDA_CHECK(cudaFree(d_price));
    CUDA_CHECK(cudaFree(d_ci));
    free(h_par);
    free(h_par0);
    free(h_price);
    free(h_ci);
    return 0;
}