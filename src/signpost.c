#include <stdint.h>
#include <os/signpost.h>
#include <pthread.h>

static os_log_t BENCHMARK_LOG;
static pthread_once_t BENCHMARK_LOG_ONCE = PTHREAD_ONCE_INIT;

static void benchmark_log_init(void) {
    BENCHMARK_LOG = os_log_create(
        "com.cmccomb.smartcore-vs-linfa",
        OS_LOG_CATEGORY_POINTS_OF_INTEREST
    );
}

static os_log_t benchmark_log(void) {
    pthread_once(&BENCHMARK_LOG_ONCE, benchmark_log_init);
    return BENCHMARK_LOG;
}

uint64_t benchmark_signpost_begin(const char *label, uint64_t iterations) {
    os_log_t log = benchmark_log();
    os_signpost_id_t identifier = os_signpost_id_generate(log);
    os_signpost_interval_begin(
        log,
        identifier,
        "operation",
        "case=%{public}s iterations=%{public}llu",
        label,
        iterations
    );
    return identifier;
}

void benchmark_signpost_end(uint64_t identifier, const char *label, uint64_t iterations) {
    os_signpost_interval_end(
        benchmark_log(),
        identifier,
        "operation",
        "case=%{public}s iterations=%{public}llu",
        label,
        iterations
    );
}
