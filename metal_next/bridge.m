#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
// Small process-local bridge. One calling thread, one fixed LDPC graph.
static id<MTLDevice> gpu;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static id<MTLBuffer> buffers[5];
static unsigned rows, edges, capacity;

const char *prepare(const char *code, unsigned *start, unsigned *to, unsigned nrows, unsigned cap) {
  @autoreleasepool {
    gpu=MTLCreateSystemDefaultDevice();
    if (!gpu) return NULL;
    queue=[gpu newCommandQueue];
    NSError *err=nil;
    id<MTLLibrary> lib=[gpu newLibraryWithSource:[NSString stringWithUTF8String:code] options:nil error:&err];
    if (!lib) { NSLog(@"%@",err); return NULL; }
    pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"layered"] error:&err];
    if (!pipeline || pipeline.threadExecutionWidth!=32) { NSLog(@"%@",err);return NULL; }
    rows=nrows; edges=start[rows]; capacity=cap;
    size_t sizes[]={6120*cap,edges*cap,rows+1,edges,cap};
    for(int i=0;i<5;i++){
      buffers[i]=[gpu newBufferWithLength:sizes[i]*4 options:MTLResourceStorageModeShared];
      if (!buffers[i]) return NULL;
    }
    memcpy(buffers[2].contents,start,4*(rows+1));
    memcpy(buffers[3].contents,to,4*edges);
    return strdup(gpu.name.UTF8String);
  }
}

double process(unsigned count, unsigned rounds, float *post, float *msg, unsigned *done) {
  @autoreleasepool {
    if(!count || count>capacity) return -1;
    memcpy(buffers[0].contents,post,4*count*6120);
    memcpy(buffers[1].contents,msg,4*count*edges);
    unsigned cfg[4]={count,rows,edges,rounds};
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    for(int i=0;i<5;i++) [enc setBuffer:buffers[i] offset:0 atIndex:i];
    [enc setBytes:cfg length:sizeof(cfg) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((count+1)/2,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return -1;}
    memcpy(post,buffers[0].contents,4*count*6120);
    memcpy(msg,buffers[1].contents,4*count*edges);
    memcpy(done,buffers[4].contents,4*count);
    return cmd.GPUEndTime-cmd.GPUStartTime;
  }
}
