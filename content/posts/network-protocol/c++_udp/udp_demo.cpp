#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

struct Socket {
    int fd;
    explicit Socket(int value) : fd(value) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "socket");
    }
    ~Socket() { ::close(fd); }
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
};

void check(int result, const char* operation) {
    if (result < 0)
        throw std::system_error(errno, std::generic_category(), operation);
}

int main(int argc, char** argv) {
    try {
        if (argc != 2 || (std::string(argv[1]) != "server" &&
                          std::string(argv[1]) != "client"))
            throw std::runtime_error("usage: udp_demo server|client");
        const bool server = std::string(argv[1]) == "server";
        Socket socket(::socket(AF_INET, SOCK_DGRAM, 0));

        timeval timeout{5, 0};
        check(::setsockopt(socket.fd, SOL_SOCKET, SO_RCVTIMEO,
                          &timeout, sizeof(timeout)), "setsockopt");
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_port = htons(5001);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const std::string message = "Hello, UDP!";

        if (server) {
            check(::bind(socket.fd, reinterpret_cast<sockaddr*>(&address),
                         sizeof(address)), "bind");
            std::cout << "Listening on 127.0.0.1:5001 (5 s timeout)" << std::endl;
        } else {
            check(::connect(socket.fd, reinterpret_cast<sockaddr*>(&address),
                            sizeof(address)), "connect");
            ssize_t sent;
            do { sent = ::send(socket.fd, message.data(), message.size(), 0); }
            while (sent < 0 && errno == EINTR);
            check(static_cast<int>(sent), "send");
            if (static_cast<std::size_t>(sent) != message.size())
                throw std::runtime_error("incomplete datagram send");
        }

        std::array<char, 1500> buffer{};
        sockaddr_in peer{};
        socklen_t peer_size = sizeof(peer);
        ssize_t received;
        do {
            received = ::recvfrom(socket.fd, buffer.data(), buffer.size(),
                                  MSG_TRUNC, reinterpret_cast<sockaddr*>(&peer),
                                  &peer_size);
        } while (received < 0 && errno == EINTR);
        if (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            throw std::runtime_error("receive wait timed out (SO_RCVTIMEO=5 s)");
        check(static_cast<int>(received), "recvfrom");
        // Linux MSG_TRUNC 返回原始数据报长度；截断的消息不得继续处理。
        if (static_cast<std::size_t>(received) > buffer.size())
            throw std::runtime_error("datagram exceeds the application limit");

        if (server) {
            ssize_t sent;
            do {
                sent = ::sendto(socket.fd, buffer.data(), received, 0,
                                reinterpret_cast<sockaddr*>(&peer), peer_size);
            } while (sent < 0 && errno == EINTR);
            check(static_cast<int>(sent), "sendto");
            if (sent != received) throw std::runtime_error("incomplete reply");
        } else {
            const std::string reply(buffer.data(), received);
            if (reply != message) throw std::runtime_error("reply mismatch");
            std::cout << reply << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
