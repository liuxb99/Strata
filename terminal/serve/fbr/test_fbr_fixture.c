/* Native integration test limited to the file this process exclusively creates.
 * Never accepts a file path; does not exercise or authorize service deployment. */
#define main fbr_unused_cli_main
#include "fbr_evict.c"
#undef main
#include <assert.h>
int main(void) {
    fbr_vm_t vm;
    fbr_read_vm(&vm);
    if (!vm.ok || vm.pressure!=1 || !vm.page) {
        puts("NOT_VERIFIED: normal host memory pressure unavailable");
        return 77;
    }
    char name[] = "bounded-fixture.XXXXXXXX";
    int fd = mkstemp(name);
    if (fd<0) { perror("fixture"); return 2; }
    const size_t size=16u<<20, block=64u<<10;
    char *buf=malloc(block); assert(buf);
    memset(buf,0x59,block);
    for(size_t x=0;x<size;x+=block) assert(write(fd,buf,block)==(ssize_t)block);
    assert(fsync(fd)==0);
    assert(lseek(fd,0,SEEK_SET)==0);
    for(size_t x=0;x<size;x+=block) assert(read(fd,buf,block)==(ssize_t)block);
    struct stat st; assert(fstat(fd,&st)==0);
    uint64_t before=0, dirty=0;
    assert(pass(fd,size,vm.page,&before,&dirty)==0);
    printf("fixture_bytes=%zu resident_before=%llu dirty_pages=%llu\n",size,(unsigned long long)(before*vm.page),(unsigned long long)dirty);
    if(dirty || before*vm.page < (4u<<20)) {
        puts("NOT_VERIFIED: fixture not clean/resident");
        close(fd);free(buf);return 77;
    }
    fbr_read_vm(&vm);
    if (!vm.ok || vm.pressure!=1) { close(fd);free(buf);return 77; }
    double t0=fbr_now(), scan=t0;
    uint64_t budget=(4u<<20), requested=0, observed=0, since=0;
    fbr_uses_t uses={0};const char *stop="PLAN_END";
    const char *act=invalidate_bounded(fd,size,vm.page,budget,&requested,&observed,t0,10,&vm,&st,&stop,&uses,&scan,&since);
    uint64_t after=0,mod=0; assert(pass(fd,size,vm.page,&after,&mod)==0);
    printf("action=%s stop=%s requested=%llu observed_window_loss=%llu full_file_residency_after=%llu\n",act,stop,(unsigned long long)requested,(unsigned long long)observed,(unsigned long long)(after*vm.page));
    assert(requested<=budget && observed<=requested);
    assert(lseek(fd,0,SEEK_SET)==0);
    for(size_t x=0;x<size;x+=block) {
        assert(read(fd,buf,block)==(ssize_t)block);
        for(size_t i=0;i<block;i++) assert(buf[i]==0x59);
    }
    struct stat end;assert(fstat(fd,&end)==0);
    assert(end.st_ino==st.st_ino && end.st_size==st.st_size &&
        end.st_mtimespec.tv_sec==st.st_mtimespec.tv_sec &&
        end.st_mtimespec.tv_nsec==st.st_mtimespec.tv_nsec);
    close(fd);free(buf);free(uses.v);
    if(requested!=budget || !observed || strcmp(stop,"BUDGET_REACHED")) {
        puts("NOT_VERIFIED: bounded eviction not confirmed");return 77;
    }
    puts("PASS: own 16MiB file, 4MiB request bound, original bytes/identity unchanged");
    return 0;
}
