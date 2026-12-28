// Test protocol on little-endian hosts. Input = row-major binary64 weights.
// Output = metadata bytes, code bytes, binary64 reconstruction and gauge.
#include "spheremap.hpp"
#include <iostream>
#include <string>

template<class T> void write_all(const std::vector<T>& x) {
    std::cout.write(reinterpret_cast<const char*>(x.data()),sizeof(T)*x.size());
    sm4::check(bool(std::cout));
}
int main(int argc,char** argv) try {
    using namespace sm4;
    check(argc==6);
    auto rows=std::stoul(argv[1]), cols=std::stoul(argv[2]);
    dimensions(rows,cols);
    check(rows*cols<=10000000);
    Matrix w(rows*cols);
    std::cin.read(reinterpret_cast<char*>(w.data()),w.size()*sizeof(double));
    check(bool(std::cin));
    auto p=quantize(w,rows,cols,std::stoi(argv[3]),std::stoi(argv[4])!=0,
                    std::stoul(argv[5]));
    write_all(p.meta);
    write_all(p.data);
    write_all(dequantize(p));
    Matrix a=w, b(w.rbegin(),w.rend()), rms(rows,1.);
    write_all(balance(a,b,rms));
    write_all(a);
    write_all(b);
    p.meta.front()=65535;
    try { (void)dequantize(p); }
    catch (const std::invalid_argument&) { return 0; }
    return 2;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
