/**
*   CS6023: GPU Programming
*   Assignment 2
*
*   Please don't change any existing code in this file.
*
*   Please add necessary memory APIs for your implementation. Use cudaFree()
*   to free up memory as soon as you're done with an allocation.
*   This will ensure that you don't run out of memory while running
*   large test cases. Use the minimum required memory for your
*   implementation. DO NOT change the kernel configuration parameters.
*/


#include <chrono>
#include <fstream>
#include <iostream>
#include <stdio.h>
#include <cuda.h>

using namespace std;

using std::cin;
using std::cout;

typedef long long ll;

# define BLOCKSIZE 1024

__global__ void Convolution(long int* mat, long int* filter, long int* ans, int m, int n, int k) {
    if (k % 2 == 0) return;

    int id = blockIdx.x * blockDim.x + threadIdx.x;

    extern __shared__ long int sfilter[];
    if((k * k) < BLOCKSIZE){
        if(threadIdx.x < k * k){
            sfilter[threadIdx.x] = filter[threadIdx.x];
        }
    }
    else{
        for(int i = threadIdx.x; i < k * k; i += BLOCKSIZE){
            sfilter[i] = filter[i];
        }
    }
    __syncthreads();


    int row = (id / BLOCKSIZE) / n;
    int col = (id / BLOCKSIZE) % n;
    ans[row * n + col] = 0;
    for(int t = 0; t < k * k; ++t){
        int i = t / k;
        int j = t % k;
        int curRow = row - k/2 + i;
        int curCol = col - k/2 + j;
        if(curRow >= 0 && curRow < m && curCol >= 0 && curCol < n) {
            ans[row * n + col] += mat[curRow * n + curCol] * sfilter[t];
        }
    }
}

int main(int argc, char** argv) {

    int m, n, k;
    cin >> m >> n >> k;

    long int* h_mat = new long int[m * n];
    long int* h_filter = new long int[k * k];
    long int* h_ans = new long int[m * n];

    for (long int i = 0; i < m * n; i++) {
        cin >> h_mat[i];
    }

    for (long int i = 0; i < k * k; i++) {
        cin >> h_filter[i];
    }

    /**
     *
     * DO NOT CHANGE ANYTHING ABOVE THIS LINE
     *
    **/

    /****************************************************Start Here***********************************************************/

    long int* mat;
    long int* filter;
    long int* ans;

    cudaFuncSetCacheConfig(Convolution, cudaFuncCachePreferShared);

    dim3 threadsPerBlock(BLOCKSIZE, 1, 1);
    dim3 blocksPerGrid(m * n, 1, 1); 

    cudaMalloc((void**)&mat, m * n * sizeof(long int));
    cudaMalloc((void**)&filter, k * k * sizeof(long int));
    cudaMalloc((void**)&ans, m * n * sizeof(long int));
    cudaMemcpy(mat, h_mat, m * n * sizeof(long int), cudaMemcpyHostToDevice);
    cudaMemcpy(filter, h_filter, k * k * sizeof(long int), cudaMemcpyHostToDevice);

    auto start = std::chrono::high_resolution_clock::now(); //keep it just before the kernel launch
    Convolution<<<blocksPerGrid, threadsPerBlock, k * k * sizeof(long int)>>>(mat, filter, ans, m, n, k);
    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now(); //keep it just after the kernel launch

    cudaMemcpy(h_ans, ans, m * n * sizeof(long int), cudaMemcpyDeviceToHost);


    cudaFree(mat);
    cudaFree(filter);
    cudaFree(ans);

    free(h_mat);
    free(h_filter);

    /*$$$$$$$$$$$$$$$$$$$$$$$$Make sure your final output from the device is stored in h_ans.$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$$*/
    std::chrono::duration<double> elapsed1 = end - start;

    /**
     *
     * DO NOT CHANGE ANYTHING BELOW THIS LINE
     *
    */

    std::ofstream file("cuda.out");
    if (file.is_open()) {
        for (long int i = 0; i < m; i++) {
            for (long int j = 0; j < n; j++) {
                file << h_ans[i * n + j] << " ";
            }
            file << "\n";
        }
        file.close();
    } else {
        std::cout << "Unable to open file";
    }

    std::ofstream file2("cuda_timing.out");
    if (file2.is_open()) {
        file2 << elapsed1.count() << "\n";
        file2.close();
    } else {
        std::cout << "Unable to open file";
    }
    free(h_ans);
    return 0;
}
