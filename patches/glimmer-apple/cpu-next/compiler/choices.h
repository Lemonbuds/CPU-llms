#pragma once
// Frozen calibration. Expects externally checked ISA and immutable operation lifetime.
namespace nextcpu {
inline int select(int kind,int n,int width){
    if(kind==16 && n==6656 && width==4)return 1;
    if(kind==16 && n==6656 && width==8)return 1;
    if(kind==16 && n==6656 && width==16)return 1;
    if(kind==18 && n==4096 && width==4)return 1;
    if(kind==18 && n==4096 && width==8)return 1;
    if(kind==18 && n==4096 && width==12)return 1;
    if(kind==18 && n==6656 && width==4)return 1;
    if(kind==18 && n==6656 && width==8)return 1;
    if(kind==18 && n==6656 && width==16)return 1;
    if(kind==18 && n==19968 && width==4)return 1;
    if(kind==18 && n==19968 && width==8)return 1;
    if(kind==21 && n==4096 && width==8)return 5;
    if(kind==21 && n==4096 && width==16)return 2;
    if(kind==21 && n==6656 && width==8)return 5;
    if(kind==21 && n==6656 && width==12)return 2;
    if(kind==21 && n==6656 && width==16)return 4;
    if(kind==21 && n==19968 && width==4)return 5;
    if(kind==21 && n==19968 && width==8)return 5;
    if(kind==21 && n==19968 && width==12)return 2;
    if(kind==21 && n==19968 && width==16)return 5;
    if(kind==22 && n==6656 && width==4)return 4;
    if(kind==22 && n==6656 && width==8)return 4;
    if(kind==22 && n==6656 && width==12)return 2;
    if(kind==22 && n==6656 && width==16)return 5;
    if(kind==22 && n==19968 && width==4)return 4;
    if(kind==22 && n==19968 && width==8)return 5;
    if(kind==22 && n==19968 && width==12)return 4;
    if(kind==22 && n==19968 && width==16)return 4;
    return 0;
}
}
