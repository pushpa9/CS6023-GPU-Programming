#include <iostream>
#include <stdio.h>
#include <cuda.h>
#include <chrono>

using namespace std;

//*******************************************

// Write down the kernels here

__global__ void tankgame(int *dxcoord, int *dycoord, int *dscore, int H, int T) {

    int i = threadIdx.x;

    extern __shared__ int sall[];
    int *sx = sall;
    int *sy = sall + T;
    int *HP = sall + 2 * T;
    int *alivecount = sall +  3 * T;
    
    if (i >= T) return;
    int k = 1;
    
    long int xstart = dxcoord[i];
    long int ystart = dycoord[i];
    sx[i] = xstart;
    sy[i] = ystart;
    if (i == 0) alivecount[0] = T;
    HP[i] = H;

    __syncthreads();

    while(alivecount[0] > 1 && HP[i] > 0){
        if ((i + k) % T == i) k++;
        int closest = -1;
        int drel = INT32_MAX;
        long int xend = sx[(i + k) % T];
        long int yend = sy[(i + k) % T];
        for (int j = 0; j < T; j++) {
            if (j != i && HP[j] > 0) {
                long int xtemp = sx[j];
                long int ytemp = sy[j];
                if ((((yend - ystart) * (xtemp - xstart)) == ((ytemp - ystart) * (xend - xstart))) && (((xtemp - xstart) * (xend - xstart)) >= 0) &&
                    (((ytemp - ystart) * (yend - ystart)) >= 0) && ((abs(xtemp - xstart) + abs(ytemp - ystart)) < drel)) {
                    closest = j;
                    drel = abs(xtemp - xstart) + abs(ytemp - ystart);
                }
            }
        }
        __syncthreads();
        k++;
        if (closest!= -1) {
            int old = atomicAdd(&HP[closest], -1);
            if (old == 1) 
                atomicAdd(&alivecount[0], -1);
            dscore[i] += 1;
        }
        __syncthreads();
   }
}

//***********************************************


int main(int argc,char **argv)
{
    // Variable declarations
    int M,N,T,H,*xcoord,*ycoord,*score;
    

    FILE *inputfilepointer;
    
    //File Opening for read
    char *inputfilename = argv[1];
    inputfilepointer    = fopen( inputfilename , "r");

    if ( inputfilepointer == NULL )  {
        printf( "input.txt file failed to open." );
        return 0; 
    }

    fscanf( inputfilepointer, "%d", &M );
    fscanf( inputfilepointer, "%d", &N );
    fscanf( inputfilepointer, "%d", &T ); // T is number of Tanks
    fscanf( inputfilepointer, "%d", &H ); // H is the starting Health point of each Tank
	
    // Allocate memory on CPU
    xcoord=(int*)malloc(T * sizeof (int));  // X coordinate of each tank
    ycoord=(int*)malloc(T * sizeof (int));  // Y coordinate of each tank
    score=(int*)malloc(T * sizeof (int));  // Score of each tank (ensure that at the end you have copied back the score calculations on the GPU back to this allocation)

    // Get the Input of Tank coordinates
    for(int i=0;i<T;i++)
    {
      fscanf( inputfilepointer, "%d", &xcoord[i] );
      fscanf( inputfilepointer, "%d", &ycoord[i] );
    }
		

    auto start = chrono::high_resolution_clock::now();

    //*********************************
    // Your Code begins here (Do not change anything in main() above this comment)
    //********************************

    int *dxcoord, *dycoord, *dscore;

    cudaMalloc((void**)&dxcoord, sizeof(int) * T);
    cudaMalloc((void**)&dycoord, sizeof(int) * T);
    cudaMalloc((void**)&dscore, sizeof(int) * T);

    cudaMemcpy(dxcoord, xcoord, sizeof(int) * T, cudaMemcpyHostToDevice);
    cudaMemcpy(dycoord, ycoord, sizeof(int) * T, cudaMemcpyHostToDevice);
    
    tankgame<<<1, T, (3 * T + 1)* sizeof(int)>>>(dxcoord, dycoord, dscore, H, T);
    cudaDeviceSynchronize();

    cudaMemcpy(score, dscore, sizeof(int) * T, cudaMemcpyDeviceToHost);

    cudaFree(dscore);
    cudaFree(dxcoord);
    cudaFree(dycoord);


    //*********************************
    // Your Code ends here (Do not change anything in main() below this comment)
    //********************************

    auto end  = chrono::high_resolution_clock::now();

    chrono::duration<double, std::micro> timeTaken = end-start;

    printf("Execution time : %f\n", timeTaken.count());

    // Output
    char *outputfilename = argv[2];
    char *exectimefilename = argv[3]; 
    FILE *outputfilepointer;
    outputfilepointer = fopen(outputfilename,"w");

    for(int i=0;i<T;i++)
    {
        fprintf( outputfilepointer, "%d\n", score[i]);
    }
    fclose(inputfilepointer);
    fclose(outputfilepointer);

    outputfilepointer = fopen(exectimefilename,"w");
    fprintf(outputfilepointer,"%f", timeTaken.count());
    fclose(outputfilepointer);

    free(xcoord);
    free(ycoord);
    free(score);
    cudaDeviceSynchronize();
    return 0;
}
