#include <chrono>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <cmath>





#define X_BOUND 1.0f
#define Y_BOUND 1.0f
#define MAX_MASS 5.0f
#define GRAVITY 1.0f


#define CUDA_CHECK(call) \
    if ((call) != cudaSuccess) { \
        std::cerr << "CUDA ERROR: " << cudaGetErrorString(call) \
                  << " at " << __LINE__ << std::endl; \
        exit(1); \
    }
;

struct Body {
    float pos_x, pos_y;
    float vel_x, vel_y;
    float mass;
};

float random_float(float min, float max) {
    return min + static_cast<float>(rand()) / RAND_MAX * (max - min);
}

void init_body(Body* body) {
    body->pos_x = random_float(-X_BOUND, X_BOUND);
    body->pos_y = random_float(-Y_BOUND, Y_BOUND);

    body->vel_x = random_float(-0.01f, 0.01f);
    body->vel_y = random_float(-0.01f, 0.01f);

    body->mass = random_float(0.1f, MAX_MASS);
}

void init_bodies(Body* bodies, int bodies_num) {
    for (int i = 0; i < bodies_num; ++i) {
        init_body(&bodies[i]);
    }
}

__global__ void kernel_step(Body* bodies, Body* bodies_new, int N, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    // Load self
    float xi = bodies[i].pos_x;
    float yi = bodies[i].pos_y;
    float vxi = bodies[i].vel_x;
    float vyi = bodies[i].vel_y;
    float mi  = bodies[i].mass;

    float fx = 0.0f;
    float fy = 0.0f;

    // compute pair of forces
    for (int j = 0; j < N; ++j) {
        float dx = bodies[j].pos_x - xi;
        float dy = bodies[j].pos_y - yi;
        float dist_sqr = dx*dx + dy*dy;
        dist_sqr = dist_sqr <= 0.0f ? 1e-5f : dist_sqr;

        float force = GRAVITY * mi * bodies[j].mass / dist_sqr;

        float dist = sqrtf(dist_sqr);

        // dont branch
        float mask = (j != i) ? 1.0f : 0.0f;

        fx += force * (dx / dist) * mask;
        fy += force * (dy / dist) * mask;
    }

    vxi += (fx / mi) * dt;
    vyi += (fy / mi) * dt;
    xi  += vxi * dt;
    yi  += vyi * dt;

    // boundary reflection
    if (xi < -X_BOUND)  { vxi *= -1.0f; xi = -X_BOUND;  }
    if (xi >  X_BOUND)  { vxi *= -1.0f; xi =  X_BOUND;  }
    if (yi < -Y_BOUND)  { vyi *= -1.0f; yi = -Y_BOUND;  }
    if (yi >  Y_BOUND)  { vyi *= -1.0f; yi =  Y_BOUND;  }

    bodies_new[i].pos_x = xi;
    bodies_new[i].pos_y = yi;
    bodies_new[i].vel_x = vxi;
    bodies_new[i].vel_y = vyi;
}

void write_step(Body* bodies, int bodies_num) {
    for (int body = 0; body < bodies_num; ++body) {
        std::cout << bodies[body].pos_x << " " << bodies[body].pos_y << ",";
    }
    std::cout << "\n";
}


int main(int argc, char** argv) {

    if (argc != 5) {
        // include is_omp and thread_count in openmp version
        std::cout << "Missing Arguments, Should pass in BODIES_NUM, STEPS, DELTA_TIME, WRITE_POS\n";
        std::cout << "Format: ./a.out BODIES_NUM STEPS DELTA_TIME WRITE_POS";
        return 1;
    }
    int bodies_num = atoi(argv[1]);
    int steps = atoi(argv[2]);
    float delta_time = atof(argv[3]);
    int write_pos = atoi(argv[4]);

    size_t size = sizeof(Body) * bodies_num;
    
    
    Body* host_bodies = new Body[bodies_num];
    init_bodies(host_bodies, bodies_num);

    Body* device_bodies;
    Body* device_bodies_new;
    CUDA_CHECK(cudaMalloc((void**)&device_bodies, size));
    CUDA_CHECK(cudaMalloc((void**)&device_bodies_new, size));

    CUDA_CHECK(cudaMemcpy(device_bodies, host_bodies, size, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_bodies_new, host_bodies, size, cudaMemcpyHostToDevice));

    int blockSize = 128;
    int gridSize = (bodies_num + blockSize - 1) / blockSize;

    // start timer
    cudaEvent_t start;
    cudaEvent_t stop;
    float time_ms = 0.0;
    
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    
    cudaEventRecord(start, 0);
    Body* bodies_temp;
    
    for (int step = 0; step < steps; ++step) {
        kernel_step<<<gridSize, blockSize>>>(device_bodies, device_bodies_new, bodies_num, delta_time);
        // Swap the memeory
        bodies_temp = device_bodies;
        device_bodies = device_bodies_new;
        device_bodies_new = bodies_temp;

        if (write_pos) {
            cudaMemcpy(host_bodies, device_bodies, size, cudaMemcpyDeviceToHost);
            write_step(host_bodies, bodies_num);
        }
    }
    
    // End Timer
    cudaEventRecord(stop, 0);
    
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&time_ms, start, stop);


    float time_s = time_ms / 1000.0;
    
    delete[] host_bodies;
    cudaFree(device_bodies);
    cudaFree(device_bodies_new);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    // no need to visualize, we already got one from omp
    std::cout << "Bodies=" << bodies_num << ",Steps=" << steps << ",time(s)=" << time_s << "\n";

    return 0;
}
