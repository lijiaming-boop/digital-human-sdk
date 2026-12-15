#include "network/http_client.h"
#include <chrono>
#include <iostream>

using namespace digital_human::network;
using namespace std::chrono_literals;

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    using Clock = std::chrono::steady_clock;
    HttpRequest request;
    request.url = argv[1];
    request.disable_proxy = true;
    request.request_timeout_ms = 3000;
    HttpResponseInfo response;
    std::string error;
    auto start = Clock::now();
    auto interrupted = [&] { return Clock::now() - start >= 80ms; };
    bool ok = HttpClient().Post(request, {}, interrupted, response, error);
    auto elapsed = Clock::now() - start;
    std::cout << error << " after " << std::chrono::duration<double, std::milli>(elapsed).count()
              << " ms\n";
    return !ok && error == "HTTP request cancelled" && elapsed < 500ms ? 0 : 1;
}
