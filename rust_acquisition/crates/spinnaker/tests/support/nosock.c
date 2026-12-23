/*
 * nosock: run a command in a process tree that cannot create a socket.
 *
 *   cc -O2 -o nosock nosock.c
 *   nosock [--errno] <command> [args...]
 *
 * Installs a seccomp filter and then execs the command. With the filter in
 * place, any socket(2) or socketpair(2) call, by any thread or child, kills
 * the whole process with SIGSYS (default), or fails with EACCES (--errno).
 *
 * It is the runner for tests/link_spinnaker.rs, the one test of this crate
 * that calls into the real libSpinnaker_C (with null handles only). GigE
 * Vision discovery and control need UDP sockets, and opening the Spinnaker
 * system enumerates network interfaces through sockets as well. A test run
 * that completes under this runner therefore did not open a system and sent
 * nothing to any camera: it never even asked for a socket.
 *
 * The filter cannot be removed once installed (PR_SET_NO_NEW_PRIVS).
 */
#define _GNU_SOURCE
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#if !defined(__x86_64__)
#error "nosock.c knows the x86-64 syscall numbers only"
#endif

int main(int argc, char **argv) {
    int deny = SECCOMP_RET_KILL_PROCESS;
    int first = 1;
    if (argc > 1 && strcmp(argv[1], "--errno") == 0) {
        deny = SECCOMP_RET_ERRNO | EACCES;
        first = 2;
    }
    if (argc <= first) {
        fprintf(stderr, "usage: %s [--errno] <command> [args...]\n", argv[0]);
        return 2;
    }
    struct sock_filter filter[] = {
        /* Refuse foreign architectures outright (their syscall numbers differ). */
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        /* The x32 ABI shares the architecture value; refuse it too. */
        BPF_JUMP(BPF_JMP | BPF_JGE | BPF_K, 0x40000000u, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_socket, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_socketpair, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, deny),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog program = {
        .len = (unsigned short)(sizeof(filter) / sizeof(filter[0])),
        .filter = filter,
    };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        perror("nosock: PR_SET_NO_NEW_PRIVS");
        return 126;
    }
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) != 0) {
        perror("nosock: PR_SET_SECCOMP");
        return 126;
    }
    execvp(argv[first], &argv[first]);
    perror("nosock: exec");
    return 127;
}
