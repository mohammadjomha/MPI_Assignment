#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255
#define MASTER 0
#define TAG_WORK 1
#define TAG_RESULT 2
#define TAG_DONE 3

int cal_pixel(double creal, double cimag) {
    double z_real = 0.0, z_imag = 0.0;
    double z_real2, z_imag2, lengthsq;
    int iter = 0;
    do {
        z_real2 = z_real * z_real;
        z_imag2 = z_imag * z_imag;
        z_imag = 2.0 * z_real * z_imag + cimag;
        z_real = z_real2 - z_imag2 + creal;
        lengthsq = z_real2 + z_imag2;
        iter++;
    } while (iter < MAX_ITER && lengthsq < 4.0);
    return iter;
}

void fill_row(int row, int *rowbuf) {
    double cimag = (row - HEIGHT / 2.0) * 4.0 / HEIGHT;
    for (int j = 0; j < WIDTH; j++) {
        double creal = (j - WIDTH / 2.0) * 4.0 / WIDTH;
        rowbuf[j] = cal_pixel(creal, cimag);
    }
}

void save_pgm(const char *filename, int image[HEIGHT][WIDTH]) {
    FILE *pgmimg = fopen(filename, "wb");
    fprintf(pgmimg, "P2\n%d %d\n255\n", WIDTH, HEIGHT);
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            fprintf(pgmimg, "%d ", image[i][j]);
        }
        fprintf(pgmimg, "\n");
    }
    fclose(pgmimg);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    
    double start = MPI_Wtime();
    
    if (rank == MASTER) {
        int (*image)[WIDTH] = malloc(sizeof(int) * WIDTH * HEIGHT);
        int next_row = 0;
        int completed_rows = 0;
        int row_num;
        int rowbuf[WIDTH];
        MPI_Status status;
        
        for (int p = 1; p < size && next_row < HEIGHT; p++) {
            MPI_Send(&next_row, 1, MPI_INT, p, TAG_WORK, MPI_COMM_WORLD);
            next_row++;
        }
        
        while (completed_rows < HEIGHT) {
            MPI_Recv(rowbuf, WIDTH, MPI_INT, MPI_ANY_SOURCE, TAG_RESULT, MPI_COMM_WORLD, &status);
            MPI_Recv(&row_num, 1, MPI_INT, status.MPI_SOURCE, TAG_RESULT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            
            for (int j = 0; j < WIDTH; j++)
                image[row_num][j] = rowbuf[j];
            
            completed_rows++;
            
            if (next_row < HEIGHT) {
                MPI_Send(&next_row, 1, MPI_INT, status.MPI_SOURCE, TAG_WORK, MPI_COMM_WORLD);
                next_row++;
            } else {
                int done = -1;
                MPI_Send(&done, 1, MPI_INT, status.MPI_SOURCE, TAG_DONE, MPI_COMM_WORLD);
            }
        }
        
        double end = MPI_Wtime();
        printf("[DYNAMIC] Execution time: %.6f seconds\n", end - start);
        save_pgm("mandelbrot_dynamic.pgm", image);
        free(image);
        
    } else {
        int row_num;
        int rowbuf[WIDTH];
        MPI_Status status;
        
        while (1) {
            MPI_Recv(&row_num, 1, MPI_INT, MASTER, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
            
            if (status.MPI_TAG == TAG_DONE)
                break;
            
            fill_row(row_num, rowbuf);
            
            MPI_Send(rowbuf, WIDTH, MPI_INT, MASTER, TAG_RESULT, MPI_COMM_WORLD);
            MPI_Send(&row_num, 1, MPI_INT, MASTER, TAG_RESULT, MPI_COMM_WORLD);
        }
    }
    
    MPI_Finalize();
    return 0;
}
