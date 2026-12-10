#include <iostream>
#include <unistd.h>

int main()
{
    long clk_tck = sysconf(_SC_CLK_TCK);

    std::cout << "CLK_TCK: " << clk_tck << std::endl;

    return 0;
}