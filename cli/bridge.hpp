#include <poll.h>
#include <sys/wait.h>
#include <unistd.h>

// One isolated worker serves the learner's high-frequency, bounded scalar queries.
class ScalarWorker {
    int request[2], answer[2];
    pid_t pid;
    int timeout;

    static void send(int fd, const void *data, size_t bytes) {
        auto first = static_cast<const char *>(data);
        while (bytes) {
            auto n = write(fd, first, bytes);
            if (n <= 0) throw runtime_error("OracleError: write failed");
            first += n;
            bytes -= n;
        }
    }

    static void receive(int fd, void *data, size_t bytes) {
        auto first = static_cast<char *>(data);
        while (bytes) {
            auto n = read(fd, first, bytes);
            if (n <= 0) throw runtime_error("OracleError: worker stopped");
            first += n;
            bytes -= n;
        }
    }

  public:
    template <class Evaluate>
    ScalarWorker(int timeout_ms, Evaluate evaluate)
        : timeout(timeout_ms) {
        if (pipe(request) || pipe(answer) || (pid = fork()) < 0) throw runtime_error("cannot start oracle");
        if (!pid) {
            close(request[1]);
            close(answer[0]);
            for (;;) {
                uint64_t size;
                receive(request[0], &size, sizeof(size));
                string data(size, '\0');
                receive(request[0], data.data(), size);
                Answer y = evaluate(data);
                send(answer[1], &y, sizeof(y));
            }
        }
        close(request[0]);
        close(answer[1]);
    }

    Answer query(const string& data) {
        uint64_t size = data.size();
        send(request[1], &size, sizeof(size));
        send(request[1], data.data(), size);
        pollfd descriptor{answer[0], POLLIN, 0};
        if (poll(&descriptor, 1, timeout) <= 0) throw runtime_error("OracleTimeout");
        Answer y;
        receive(answer[0], &y, sizeof(y));
        return y;
    }

    ~ScalarWorker() {
        kill(pid, SIGKILL);
        waitpid(pid, nullptr, 0);
        close(request[1]);
        close(answer[0]);
    }
};
