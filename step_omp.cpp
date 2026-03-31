#include <omp.h>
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

void init_bodies(std::vector<Body>& bodies, int bodies_num) {
    for (int i = 0; i < bodies_num; ++i) {
        init_body(&bodies[i]);
    }
}


void write_step(const std::vector<Body>& bodies, int bodies_num) {
    for (int body = 0; body < bodies_num; ++body) {
        std::cout << bodies[body].pos_x << " " << bodies[body].pos_y << ",";
    }
    std::cout << "\n";
}

void step_omp(std::vector<Body>& bodies, int bodies_num, float delta_time, int num_threads) {
    // Temporary arrays to accumulate forces
    std::vector<float> force_x(bodies_num, 0.0f);
    std::vector<float> force_y(bodies_num, 0.0f);
    
    // Parallel region
    #pragma omp parallel num_threads(num_threads)
    {
        // Each thread gets private copies of force arrays
        std::vector<float> local_fx(bodies_num, 0.0f);
        std::vector<float> local_fy(bodies_num, 0.0f);

        // Parallel outer loop
        #pragma omp for schedule(dynamic)
        for (int i = 0; i < bodies_num; ++i) {
            for (int j = i + 1; j < bodies_num; ++j) {
                float dx = bodies[j].pos_x - bodies[i].pos_x;
                float dy = bodies[j].pos_y - bodies[i].pos_y;
                
                float dist_sqr = dx*dx + dy*dy;
                dist_sqr = dist_sqr == 0.0f ? 1e-5f : dist_sqr;
                
                float force = GRAVITY * bodies[i].mass * bodies[j].mass / dist_sqr;
                
                float dist = std::sqrt(dist_sqr);
                
                float fx = force * (dx / dist);
                float fy = force * (dy / dist);

                local_fx[i] += fx;
                local_fy[i] += fy;
                local_fx[j] -= fx;
                local_fy[j] -= fy;
            }
        }

        // Combine thread-local arrays into the shared arrays
        #pragma omp critical
        for (int i = 0; i < bodies_num; ++i) {
            force_x[i] += local_fx[i];
            force_y[i] += local_fy[i];
        }
    }
    
    // Update velocities and positions
    #pragma omp parallel for num_threads(num_threads) schedule(static)
    for (int i = 0; i < bodies_num; ++i) {
        bodies[i].vel_x += (force_x[i] / bodies[i].mass) * delta_time;
        bodies[i].vel_y += (force_y[i] / bodies[i].mass) * delta_time;

        bodies[i].pos_x += bodies[i].vel_x * delta_time;
        bodies[i].pos_y += bodies[i].vel_y * delta_time;

        // Boundary reflection
        if (bodies[i].pos_x < -X_BOUND || bodies[i].pos_x > X_BOUND) {
            bodies[i].vel_x *= -1.0f;
        }
        if (bodies[i].pos_y < -Y_BOUND || bodies[i].pos_y > Y_BOUND) {
            bodies[i].vel_y *= -1.0f;
        }
    }
}



int main(int argc, char** argv) {
    srand(time(NULL));
    if (argc != 6) {
        // include is_omp and thread_count in openmp version
        std::cout << "Missing Arguments, Should pass in BODIES_NUM, STEPS, WRITE_POS, DELTA_TIME, and THREAD_COUNT\n";
        std::cout << "Format: ./a.out BODIES_NUM STEPS WRITE_POS DELTA_TIME THREAD_COUNT";
        return 1;
    }
    int bodies_num = atoi(argv[1]);
    int steps = atoi(argv[2]);
    int write_pos = atoi(argv[3]); // whether to write the pos of bodies
    float delta_time = atof(argv[4]);
    int thread_count = atoi(argv[5]);
    
    
    std::vector<Body> bodies(bodies_num);
    init_bodies(bodies, bodies_num);
    
    // Start timer
    auto t0 = std::chrono::high_resolution_clock::now();
    
    for (int step = 0; step < steps; ++step) {
        step_omp(bodies, bodies_num, delta_time, thread_count);
        if (write_pos) {
            write_step(bodies, bodies_num);
        }
    }
    
    // End Timer
    auto t1 = std::chrono::high_resolution_clock::now();
    
    double elapsed = std::chrono::duration<double>(t1 - t0).count();
    
    // write to the file, not std::cout? How?
    std::cout << "Bodies=" << bodies_num << ",Steps=" << steps << ",time(s)=" << elapsed << "\n";

    return 0;
}

