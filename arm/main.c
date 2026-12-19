#include <stdio.h>
#include <math.h>

/* All angles in the simulation are radians. */
#define PI 3.14159265358979323846
#define DT 0.005
#define STEPS 1000
#define LENGTH 0.3
#define GRAVITY 9.81
#define DAMPING 0.15
#define NOMINAL_MASS 1.0
#define KP 12.0
#define KD 2.0
#define TORQUE_LIMIT 5.0

typedef struct {
    double angle;
    double velocity;
} State;

typedef struct {
    const char *name;
    const char *filename;
    double mass;
    int gravity_compensation;
} Experiment;

typedef struct {
    double rmse_deg;
    double final_mae_deg;
    double saturation_percent;
} Metrics;

double target_angle(double time)
{
    if (time >= 0.5) {
        return 30.0 * PI / 180.0;
    }
    return 0.0;
}

double controller(State state, double target, int compensate)
{
    /* Derivative on measured velocity avoids a target-step kick. */
    double torque = KP * (target - state.angle) - KD * state.velocity;
    if (compensate) {
        torque += NOMINAL_MASS * GRAVITY * LENGTH * sin(state.angle);
    }
    return torque;
}

double clamp_torque(double torque)
{
    if (torque > TORQUE_LIMIT) {
        return TORQUE_LIMIT;
    }
    if (torque < -TORQUE_LIMIT) {
        return -TORQUE_LIMIT;
    }
    return torque;
}

State advance(State state, double mass, double torque)
{
    double acceleration = (torque - DAMPING * state.velocity
        - mass * GRAVITY * LENGTH * sin(state.angle))
        / (mass * LENGTH * LENGTH);

    /* Semi-implicit Euler: velocity first, then angle with NEW velocity. */
    state.velocity += acceleration * DT;
    state.angle += state.velocity * DT;
    return state;
}

int run_experiment(Experiment experiment, Metrics *metrics)
{
    State state = {0.0, 0.0};
    double squared_error_sum = 0.0;
    double final_absolute_error_sum = 0.0;
    int final_samples = 0;
    int saturated_steps = 0;
    FILE *file = fopen(experiment.filename, "w");

    if (file == NULL) {
        perror(experiment.filename);
        return 0;
    }
    fprintf(file, "time_s,target_rad,angle_rad,velocity_rad_s,"
        "error_rad,command_torque_Nm,applied_torque_Nm,saturated\n");

    /* Each row describes the start of one DT-long control interval. */
    for (int step = 0; step < STEPS; step++) {
        double time = step * DT;
        double target = target_angle(time);
        double error = target - state.angle;
        double command = controller(state, target,
            experiment.gravity_compensation);
        double applied = clamp_torque(command);
        int saturated = fabs(command) > TORQUE_LIMIT;

        squared_error_sum += error * error;
        saturated_steps += saturated;
        if (time >= 4.0) {
            final_absolute_error_sum += fabs(error);
            final_samples++;
        }
        fprintf(file, "%.3f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%d\n",
            time, target, state.angle, state.velocity, error,
            command, applied, saturated);
        state = advance(state, experiment.mass, applied);
    }

    /* Check buffered write errors as well as file-close errors. */
    int write_failed = ferror(file);
    int close_failed = fclose(file);
    if (write_failed || close_failed != 0) {
        fprintf(stderr, "Could not finish writing %s\n", experiment.filename);
        return 0;
    }
    metrics->rmse_deg = sqrt(squared_error_sum / STEPS) * 180.0 / PI;
    metrics->final_mae_deg = final_absolute_error_sum / final_samples
        * 180.0 / PI;
    metrics->saturation_percent = 100.0 * saturated_steps / STEPS;
    return 1;
}

int main(void)
{
    Experiment experiments[4] = {
        {"A1", "A1.csv", 1.0, 0},
        {"A2", "A2.csv", 1.5, 0},
        {"B1", "B1.csv", 1.0, 1},
        {"B2", "B2.csv", 1.5, 1}
    };

    printf("RMSE: [0,5) s; final MAE: [4,5) s; angles: degrees\n");
    printf("Run  Controller  Mass(kg)  RMSE(deg)  Final MAE(deg)  Sat(%%)\n");
    for (int i = 0; i < 4; i++) {
        Metrics metrics;
        if (!run_experiment(experiments[i], &metrics)) {
            return 1;
        }
        printf("%-4s %-11s %7.1f %10.6f %15.6f %7.2f\n",
            experiments[i].name,
            experiments[i].gravity_compensation ? "PD+gravity" : "PD",
            experiments[i].mass, metrics.rmse_deg,
            metrics.final_mae_deg, metrics.saturation_percent);
    }
    return 0;
}
