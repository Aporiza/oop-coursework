NAME = xsai-operator
SRCS = main.c

AM_HOME ?= $(HOME)/xsai-work/nexus-am
LLVM_HOME ?= $(HOME)/xsai-work/llvm

override ARCH := riscv64-xs
override TOOLCHAIN := LLVM
CFLAGS += -ffreestanding

export ARCH TOOLCHAIN CFLAGS AM_HOME LLVM_HOME MARCH CC_OPT EXTRA_CFLAGS

include $(AM_HOME)/Makefile.app
