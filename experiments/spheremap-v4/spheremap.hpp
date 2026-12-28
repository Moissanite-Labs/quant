#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sm4 {
using Byte = std::uint8_t;
using Word = std::uint16_t;
using Block = std::array<double,64>;
using Codes = std::array<Byte,64>;
using Bytes = std::vector<Byte>;
using Matrix = std::vector<double>;
constexpr double tau = 6.283185307179586476925286766559;
inline void check(bool ok) {
    if (!ok) throw std::invalid_argument("sm4: invalid input");
}
inline void dimensions(std::size_t rows, std::size_t cols) {
    check(rows && cols && rows <= std::numeric_limits<std::size_t>::max()/cols);
}

inline void pack(const Codes& ids, int b, Bytes& out) {
    check(b>=2 && b<=5);
    std::uint32_t u=0;
    int k=0;
    for (Byte i: ids) {
        check(i < (1<<b));
        u |= std::uint32_t(i)<<k;
        k+=b;
        if (k>=8) {
            out.push_back(Byte(u));
            u>>=8;
            k-=8;
        }
    }
}
inline Codes unpack(const Byte* raw, std::size_t len, int b) {
    check(raw && b>=2 && b<=5 && len==std::size_t(8*b));
    Codes ids{};
    unsigned u=0;
    int k=0;
    for (Byte& i: ids) {
        if (k<b) {
            u |= unsigned(*raw++)<<k;
            k+=8;
        }
        i=Byte(u&((1<<b)-1));
        u>>=b;
        k-=b;
    }
    return ids;
}

inline void hadamard(Block& a) {
    for (int h=1; h<64; h*=2) {
        for (int j=0; j<64; j+=2*h) {
            for (int i=j; i<j+h; ++i) {
                double x=a[i], y=a[i+h];
                a[i]=x+y;
                a[i+h]=x-y;
            }
        }
    }
    for (double& x: a) x*=.125;
}
inline std::vector<Block> signs(std::size_t cols, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<Block> d(cols/64);
    for (auto& a: d)
        for (auto& x: a) x=(rng()&1) ? 1. : -1.;
    return d;
}
inline Word gain_code(double x, int f) {
    int e=0;
    if (x<=0) return 0;
    std::frexp(std::min(65504.,x),&e);
    e=std::max(-14,e-1);
    int m=int(std::floor(std::ldexp(std::min(65504.,x),f-e)+.5));
    return Word(std::min(((e+14)<<f)+m,(31<<f)-1));
}
inline double gain(Word header, int f) {
    int e=(header>>f)&31;
    check(e!=31);
    int m=(header&((1<<f)-1))+(e ? 1<<f : 0);
    return std::ldexp(double(m),std::max(1,e)-15-f);
}

struct Ring { int offset, count; double radius, phase; };
struct Book {
    Matrix level, mids;
    std::vector<Ring> rings;
    std::vector<std::array<double,2>> xy;
    Book(Matrix positive, std::vector<int> counts, Matrix radii) {
        for (auto it=positive.rbegin(); it!=positive.rend(); ++it) level.push_back(-*it);
        level.insert(level.end(),positive.begin(),positive.end());
        for (std::size_t i=1; i<level.size(); ++i)
            mids.push_back(.5*(level[i-1]+level[i]));
        constexpr int half[]={0,0,1,1,0,0,0,1,0,0};
        for (std::size_t j=0; j<counts.size(); ++j) {
            double phase=half[j]*.5;
            rings.push_back({int(xy.size()),counts[j],radii[j],phase});
            for (int i=0; i<counts[j]; ++i) {
                double t=(i+phase)*(tau/counts[j]);
                xy.push_back({radii[j]*std::cos(t),radii[j]*std::sin(t)});
            }
        }
    }
};
inline const Book& book(int b) {
    static const Book two({.45278003,1.51041761},{6,10},{.7462182,1.81796619});
    static const Book three({.24509418,.75600528,1.34390928,2.15194570},
        {4,10,15,18,17},{.29244301,.73213829,1.22113134,1.79710536,2.58170160});
    static const Book four({.12841796875,.387939453125,.65673828125,.9423828125,
        1.255859375,1.6181640625,2.068359375,2.732421875},
        {6,13,19,25,30,33,35,36,33,26},{.20126356,.44618931,.68848744,.93723791,
        1.19902336,1.47959842,1.78969132,2.14976136,2.59785674,3.23899265});
    static const Book five({.06588966,.19805183,.33137831,.46669952,.60493362,
        .74713570,.89456512,1.04878332,1.21180438,1.38634034,1.57622808,
        1.78723322,2.02872840,2.31773940,2.69111958,3.26073249},{},{});
    check(b>=2 && b<=5);
    return b==2 ? two : b==3 ? three : b==4 ? four : five;
}
inline Block decode_codes(const Codes& ids, int b, bool polar) {
    const Book& t=book(b);
    Block c{};
    if (!polar) {
        for (int i=0; i<64; ++i) c[i]=t.level.at(ids[i]);
    } else {
        for (int i=0; i<64; i+=2) {
            auto v=t.xy.at(ids[i]+(int(ids[i+1])<<b));
            c[i]=v[0];
            c[i+1]=v[1];
        }
    }
    return c;
}
struct Fit {
    Word meta=0;
    Codes ids{};
    double loss=std::numeric_limits<double>::infinity();
};
inline Fit fit(const Block& a, const Block& d, int b, int f) {
    const Book& t=book(b);
    double norm=0.;
    for (double x: a) {
        check(std::abs(x)<=65504.);
        norm+=x*x;
    }
    Fit best;
    for (int mode=0; mode<(b==5 ? 2 : 4); ++mode) {
        Block z=a;
        if (mode&1) {
            for (int i=0; i<64; ++i) z[i]*=d[i];
            hadamard(z);
        }
        // Cache each panel's nearest sector through all scale updates.
        struct Candidate { int id; double norm, twice_dot; };
        Candidate cand[32][10]{};
        if (mode>=2) {
            for (int i=0; i<64; i+=2) {
                double theta=std::atan2(z[i+1],z[i])/tau;
                int j=0;
                for (const auto& r:t.rings) {
                    int sector=int(std::floor(theta*r.count-r.phase+.5));
                    int k=r.offset+(sector+r.count)%r.count;
                    auto v=t.xy[k];
                    cand[i/2][j++]={k,r.radius*r.radius,2*(z[i]*v[0]+z[i+1]*v[1])};
                }
            }
        }
        Codes ids{};
        Word u=gain_code(std::sqrt(norm/64.),f);
        for (int iter=0; iter<=3; ++iter) {
            double s=gain(u,f);
            if (mode<2) {
                for (int i=0; i<64; ++i) {
                    auto it=std::lower_bound(t.mids.begin(),t.mids.end(),z[i]/std::max(s,1.e-30));
                    ids[i]=Byte(it-t.mids.begin());
                }
            } else {
                for (int i=0; i<64; i+=2) {
                    double val=std::numeric_limits<double>::infinity();
                    int k=0;
                    for (std::size_t j=0; j<t.rings.size(); ++j) {
                        auto p=cand[i/2][j];
                        double cost=s*p.norm-p.twice_dot;
                        if (cost<val) { val=cost; k=p.id; }
                    }
                    ids[i]=Byte(k&((1<<b)-1));
                    ids[i+1]=Byte(k>>b);
                }
            }
            auto c=decode_codes(ids,b,mode>=2);
            double dot=0., den=0., loss=0.;
            for (int i=0; i<64; ++i) {
                dot+=z[i]*c[i];
                den+=c[i]*c[i];
                double e=z[i]-s*c[i];
                loss+=e*e;
            }
            if (iter==3) {
                if (loss<best.loss) best={Word(u|(mode<<(f+5))),ids,loss};
            } else u=gain_code(dot/den,f);
        }
    }
    return best;
}

struct Packed {
    std::size_t rows, cols;
    int bits;
    std::uint32_t seed;
    bool mixed;
    std::vector<Word> meta;
    Bytes data;
    void validate_shape() const {
        dimensions(rows,cols);
        check(cols%(mixed ? 128 : 64)==0 && bits>=(mixed?3:2) && bits<=4);
    }
};
inline Packed quantize(const Matrix& w, std::size_t rows, std::size_t cols,
                       int bits=4, bool mixed=false, std::uint32_t seed=20261227) {
    Packed p{rows,cols,bits,seed,mixed,{},{}};
    p.validate_shape();
    check(w.size()==rows*cols);
    const auto d=signs(cols,seed);
    const auto groups=w.size()/64;
    p.meta.reserve(groups);
    p.data.reserve(groups*(8*bits));
    for (std::size_t g=0; g<groups; g+=mixed ? 2 : 1) {
        Fit picks[2][3];
        for (int i=0; i<(mixed ? 2 : 1); ++i) {
            Block a{};
            std::copy_n(w.data()+64*(g+i),64,a.begin());
            for (int j=0; j<(mixed ? 3 : 1); ++j)
                picks[i][j]=fit(a,d[(g+i)%d.size()],bits+(j==0?0:j==1?1:-1),mixed?8:9);
        }
        int which=0;
        if (mixed) {
            double cost=picks[0][0].loss+picks[1][0].loss;
            for (int j=1; j<=2; ++j) {
                double next=picks[0][j].loss+picks[1][3-j].loss;
                if (next<cost) { which=j; cost=next; }
            }
        }
        for (int i=0; i<(mixed ? 2 : 1); ++i) {
            int j=(which && i) ? 3-which : which;
            const auto& a=picks[i][j];
            p.meta.push_back(Word(a.meta|(j==1 ? 32768 : 0)));
            pack(a.ids,bits+(j==0?0:j==1?1:-1),p.data);
        }
    }
    return p;
}
inline Matrix dequantize(const Packed& p) {
    p.validate_shape();
    const auto groups=p.rows*p.cols/64;
    check(p.meta.size()==groups && p.data.size()==groups*(8*p.bits));
    auto d=signs(p.cols,p.seed);
    Matrix w(p.rows*p.cols);
    std::size_t pos=0;
    const int f=p.mixed ? 8 : 9;
    for (std::size_t g=0; g<groups; ++g) {
        int b=p.bits;
        Word m=p.meta[g];
        if (p.mixed) {
            int me=m>>15, other=p.meta[g^1]>>15;
            check(me+other<=1);
            b+=me-other;
        }
        int mode=(m>>(f+5))&3;
        check((mode<2 || b!=5) && pos+8*b<=p.data.size());
        auto ids=unpack(p.data.data()+pos,8*b,b);
        pos+=8*b;
        Block z=decode_codes(ids,b,mode>=2);
        if (mode&1) {
            hadamard(z);
            for (int j=0; j<64; ++j) z[j]*=d[g%d.size()][j];
        }
        double s=gain(m,f);
        for (int j=0; j<64; ++j) w[64*g+j]=z[j]*s;
    }
    return w;
}

// Positive dyadic seam for a row-major A(rows x in), B(out x rows).
// A and B stay in host memory. rms is the activation RMS at their seam.
inline Matrix balance(Matrix& a, Matrix& b, const Matrix& rms, std::size_t tie=1) {
    auto n=rms.size();
    check(n && tie && n%tie==0 && !a.empty() && !b.empty() && a.size()%n==0 &&
          b.size()%n==0 && &a!=&b && &a!=&rms && &b!=&rms);
    Matrix l(n/tie), r(n/tie), h(n/tie), d(n);
    auto peak=[](double& v, double x) {
        check(std::isfinite(x));
        v=std::max(v,std::abs(x));
    };
    for (std::size_t j=0; j<n; ++j) {
        check(rms[j]>=0);
        peak(h[j/tie],rms[j]);
    }
    for (std::size_t i=0; i<a.size(); ++i) peak(l[i/(a.size()/n)/tie],a[i]);
    for (std::size_t i=0; i<b.size(); ++i) peak(r[(i%n)/tie],b[i]);
    for (auto v : {&l,&r,&h}) {
        double m=std::max(1.e-30,*std::max_element(v->begin(),v->end()));
        for (double& x:*v) x/=m;
    }
    for (std::size_t i=0; i<n; ++i) {
        double x=std::max(l[i/tie],h[i/tie]), y=r[i/tie];
        double e=x>0 && y>0 ? .5*(std::log2(std::max(y,1.e-30))-
                                  std::log2(std::max(x,1.e-30))) : 0.;
        d[i]=std::exp2(std::clamp(std::floor(e+.5),-6.,6.));
    }
    for (std::size_t i=0; i<a.size(); ++i) a[i]*=d[i/(a.size()/n)];
    for (std::size_t i=0; i<b.size(); ++i) b[i]/=d[i%n];
    return d;
}
} // namespace sm4
