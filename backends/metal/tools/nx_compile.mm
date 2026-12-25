// nx_compile FILE [PREFIX]: compile a kernel source as the engine does and build every pipeline whose name starts with
// PREFIX. Uses the driver's compiler only, no GPU time, so it needs no turn on the GPU lock.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(int argc, char** argv) { @autoreleasepool {
  id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError* err = nil;
  NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&err];
  MTLCompileOptions* o = [MTLCompileOptions new]; o.languageVersion = MTLLanguageVersion4_1; o.mathMode = MTLMathModeSafe;
  id<MTLLibrary> l = [d newLibraryWithSource:src options:o error:&err];
  if (!l) { NSArray* a = [err.localizedDescription componentsSeparatedByString:@"\n"]; int n = 0; for (NSString* s in a) if ([s containsString:@"error:"] && n++ < 6) printf("%s\n", s.UTF8String); return 1; }
  const char* pre = argc > 2 ? argv[2] : "nx_"; int bad = 0, ok = 0;
  for (NSString* n in l.functionNames) { if (strncmp(n.UTF8String, pre, strlen(pre))) continue;
    id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:[l newFunctionWithName:n] error:&err];
    if (!p) { bad++; printf("%s: %s\n", n.UTF8String, [err.localizedDescription substringToIndex:MIN((NSUInteger)200, err.localizedDescription.length)].UTF8String); continue; }
    ok++; if (p.maxTotalThreadsPerThreadgroup < 1024) printf("%-26s max threads %4lu, threadgroup memory %lu\n", n.UTF8String, (unsigned long)p.maxTotalThreadsPerThreadgroup, (unsigned long)p.staticThreadgroupMemoryLength); }
  printf("%d pipelines ok, %d failed\n", ok, bad); return bad; } }
