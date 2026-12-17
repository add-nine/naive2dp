#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <sys/wait.h>
#include <unistd.h>

namespace n2dp_oracle {

// Reuse the loaded executable, never the state modified by naive(). The driver
// rewinds the three standard files before each request. Only the parent talks
// to the driver through these two pipes.
inline void serve(int request, int reply) {
    auto send = [&](std::int32_t value) {
        if (write(reply, &value, sizeof(value)) != sizeof(value)) _exit(1);
    };
    char token;
    while (read(request, &token, 1) == 1) {
        pid_t pid = fork();
        if (pid < 0) _exit(1);
        if (pid == 0) {
            close(request);
            close(reply);
            return;
        }
        send(pid);
        int status;
        while (waitpid(pid, &status, 0) < 0) {
            if (errno != EINTR) _exit(1);
        }
        send(WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status));
    }
    _exit(0);
}

} // namespace n2dp_oracle
