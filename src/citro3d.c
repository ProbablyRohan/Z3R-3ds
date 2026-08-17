/*
 * citro3d.c - Citro3D Rendering Backend
 *
 * Part of the zelda3 C reimplementation of The Legend of Zelda: A Link to the Past.
 *
 * This file implements the GPU-accelerated rendering pipeline using Citro3D
 * texture upload, and display. The renderer
 * draws a fullscreen quad textured with the emulated SNES framebuffer, supporting:
 *   - Aspect-ratio-correct letterboxing/pillarboxing
 *   - Optional bilinear filtering vs. nearest-neighbor (pixel-perfect) scaling
 *
 * The renderer exposes its functionality through a RendererFuncs vtable that
 * main.c uses to abstract over different rendering backends.
 */

// 3DS specific
#include <3ds/svc.h>
#include <citro3d.h>
#include <stdio.h>
#include <stdbool.h>
#include <string.h>
// Project-wide fixed-width integer typedefs (uint8, uint16, etc.)
#include "types.h"
// Utility functions including Die() for fatal error reporting
#include "util.h"
// User configuration (shader paths, filtering, aspect ratio settings)
#include "config.h"
// vertex shader
#include "vshader_shbin.h"

// Render target flags
#define DISPLAY_TRANSFER_FLAGS \
(GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) | \
GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) | GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGBA8) | \
GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO))

// Texture transfer flags
#define TEXTURE_TRANSFER_FLAGS \
(GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(1) | GX_TRANSFER_RAW_COPY(0) | \
GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) | GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGBA8) | \
GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO))

// citro3d texture size (has to be power of two)
#define PIXEL_BUFFER_SIZE (SCREEN_WIDTH * SCREEN_HEIGHT)
#define SCREEN_WIDTH 512
#define SCREEN_HEIGHT 256

// center screen when cropping
#define CROP_OFFSET 8

/* --- Module-level state for the Citro3D renderer --- */

C3D_RenderTarget* renderScr;
// CPU-side pixel buffer that receives the emulated SNES framebuffer (BGRA format)
static uint32_t g_pixel_buffer[PIXEL_BUFFER_SIZE];
// Current allocation size of g_screen_buffer in pixels (width * height)
int size = PIXEL_BUFFER_SIZE * 4;
// Dimensions of the current frame being drawn (typically 256x224 or 512x448)
static uint32_t g_draw_width, g_draw_height;
// The GPU texture that receives each frame's pixel data, with cached dimensions
static C3D_Tex ctr_texture;
// Default shader program from citro3d example
static DVLB_s* vshader_dvlb;
static shaderProgram_s program;
// Matrix projection (required for Orthographic projection)
static int uLoc_projection;
static C3D_Mtx projection;

/*
 * Citro3DRenderer_Init - Sets up the rendering pipeline.
 *
 * Parameters:
 *   window - SDL window, which is ignored by the renderer
 *
 * Returns: true on success, false on failure
 *
 * This function performs the full one-time GPU setup:
 *   1. Initializes our render target
 *   2. Load vertex shader and create shader program
 *   3. Configures attributes for use with the vertex shader (format is ignored in immediate mode)
 *   4. Creates a fullscreen quad (two triangles as a triangle strip)
 *   5. Configure Texture enviroment to take ARGB color instead of ABGR
 */
static bool Citro3DRenderer_Init(SDL_Window *window) {
  // Initialize the render target
  C3D_Init(C3D_DEFAULT_CMDBUF_SIZE);
  renderScr = C3D_RenderTargetCreate(240, 400, GPU_RB_RGBA8, GPU_RB_DEPTH24_STENCIL8);
  C3D_RenderTargetSetOutput(renderScr, GFX_TOP, GFX_LEFT, DISPLAY_TRANSFER_FLAGS);

  // Load the vertex shader, create a shader program and bind it
  vshader_dvlb = DVLB_ParseFile((u32*)vshader_shbin, vshader_shbin_size);
  shaderProgramInit(&program);
  shaderProgramSetVsh(&program, &vshader_dvlb->DVLE[0]);
  C3D_BindProgram(&program);

  // Configure attributes for use with the vertex shader
  // Attribute format and element count are ignored in immediate mode
  C3D_AttrInfo* attrInfo = C3D_GetAttrInfo();
  AttrInfo_Init(attrInfo);
  AttrInfo_AddLoader(attrInfo, 0, GPU_FLOAT, 3); // v0=position
  AttrInfo_AddLoader(attrInfo, 1, GPU_FLOAT, 2); // v1=texture

  // Initialize framebuffer texture
  C3D_TexInit(&ctr_texture, SCREEN_WIDTH, SCREEN_HEIGHT, GPU_RGBA8);

  // Required because the 3DS projection is rotated clockwise to 90 degrees
  Mtx_OrthoTilt(&projection, 0.0, 400.0, 0.0, 240.0, -1.0, 1.0, true);

  // Get the location of the uniforms
  uLoc_projection = shaderInstanceGetUniformLocation(program.vertexShader, "projection");

  /*
  * Change to color channel order from BGRA to ABGR
  * Colors in Hexadecimal are formated in ABGR which is used by 3DS's framebuffer
  * We first need to extract each color from its mask (constant) and sum it with the previous stage
  */

  C3D_TexEnv *env = C3D_GetTexEnv(0);
  C3D_TexEnvInit(env);
  C3D_TexEnvSrc(env, C3D_RGB, GPU_TEXTURE0, GPU_CONSTANT, GPU_PREVIOUS);
  C3D_TexEnvOpRgb(env, GPU_TEVOP_RGB_SRC_G,
                  GPU_TEVOP_RGB_SRC_COLOR,
                  GPU_TEVOP_RGB_SRC_COLOR);
  C3D_TexEnvFunc(env, C3D_RGB, GPU_MODULATE);
  C3D_TexEnvSrc(env, C3D_Alpha, GPU_CONSTANT, GPU_CONSTANT, GPU_CONSTANT);
  C3D_TexEnvFunc(env, C3D_Alpha, GPU_REPLACE);
  C3D_TexEnvColor(env, 0xFF0000FF); //red

  env = C3D_GetTexEnv(1);
  C3D_TexEnvInit(env);
  C3D_TexEnvSrc(env, C3D_RGB, GPU_TEXTURE0, GPU_CONSTANT, GPU_PREVIOUS);
  C3D_TexEnvOpRgb(env, GPU_TEVOP_RGB_SRC_B,
                  GPU_TEVOP_RGB_SRC_COLOR,
                  GPU_TEVOP_RGB_SRC_COLOR);
  C3D_TexEnvFunc(env, C3D_RGB, GPU_MULTIPLY_ADD);
  C3D_TexEnvColor(env, 0xFF00FF00);//green

  env = C3D_GetTexEnv(2);
  C3D_TexEnvInit(env);
  C3D_TexEnvSrc(env, C3D_RGB, GPU_TEXTURE0, GPU_CONSTANT, GPU_PREVIOUS);
  C3D_TexEnvOpRgb(env, GPU_TEVOP_RGB_SRC_ALPHA,
                  GPU_TEVOP_RGB_SRC_COLOR,
                  GPU_TEVOP_RGB_SRC_COLOR);
  C3D_TexEnvFunc(env, C3D_RGB, GPU_MULTIPLY_ADD);
  C3D_TexEnvColor(env, 0xFFFF0000); //blue

  return true;
}

/*
 * Citro3DRenderer_Destroy - Cleanup stub for the Citro3D renderer.
 *
 * This frees our shader program and deinitializes our renderer
 */
static void Citro3DRenderer_Destroy() {
  // Free the shader program
  shaderProgramFree(&program);
  DVLB_Free(vshader_dvlb);

  C3D_Fini();
  gfxExit();
}

/*
 * Citro3DRenderer_BeginDraw - Prepares a CPU-side pixel buffer for the next frame.
 *
 * Parameters:
 *   width  - Frame width in pixels (e.g., 256 for standard SNES, 512 for hi-res)
 *   height - Frame height in pixels (e.g., 224 or 448)
 *   pixels - [out] Pointer set to the writable BGRA pixel buffer
 *   pitch  - [out] Byte stride between rows (width * 4 for 32-bit BGRA)
 *
 * The caller (PPU renderer) writes pixel data into the returned buffer between
 * BeginDraw and EndDraw calls. The buffer is lazily reallocated only when the
 * frame dimensions increase, avoiding per-frame allocation overhead.
 */
static void Citro3DRenderer_BeginDraw(int width, int height, uint8 **pixels, int *pitch) {
  // force it to be 400x240
  g_draw_width = 400;
  g_draw_height =  240;
  *pixels = (u8*)g_pixel_buffer;
  *pitch = width * 4;
}


/*
 * Citro3DRenderer_EndDraw - Uploads the CPU framebuffer to the GPU and presents the frame.
 *
 * This is called after the PPU renderer has finished writing pixels into the buffer
 * provided by BeginDraw. The function:
 *   1. Computes a viewport that preserves the SNES aspect ratio (unless overridden)
 *   2. Uploads pixel data to the GPU texture (fast SubImage path if dimensions match)
 *   3. Clears the window to black (for letterbox/pillarbox bars)
 *   4. Renders the textured quad using either the default program or the custom shader
 *   5. Swaps the front/back buffers to display the frame
 */
static void Citro3DRenderer_EndDraw(int crop_left, int crop_width) {
  int drawable_width = 512;
  int drawable_height = 256;
  uint32_t *texture_buffer = (u32 *)g_pixel_buffer + crop_left - CROP_OFFSET; // buffer + crop_left * 4

  C3D_FrameBegin(C3D_FRAME_SYNCDRAW);

  // create buffer to copy our current buffer
  u8 *pixelbuffer = (u8*)linearAlloc(size);
  memset(pixelbuffer, 0, size);

  memcpy(pixelbuffer, texture_buffer, size);

  // Clear to black so letterbox/pillarbox bars are black, not garbage
  C3D_RenderTargetClear(renderScr, C3D_CLEAR_ALL, C3D_CLEAR_COLOR, 0);
  C3D_FrameDrawOn(renderScr);
  C3D_FVUnifMtx4x4(GPU_VERTEX_SHADER, uLoc_projection, &projection);

  GSPGPU_FlushDataCache(pixelbuffer, size);
  C3D_SyncDisplayTransfer((u32*)pixelbuffer, GX_BUFFER_DIM(drawable_width, drawable_height),
                          (u32*)ctr_texture.data, GX_BUFFER_DIM(drawable_width, drawable_height),
                          TEXTURE_TRANSFER_FLAGS);

  // Choose texture filtering: GPU_LINEAR for smooth upscaling, GPU_NEAREST for
  // crisp pixel-perfect rendering that preserves the retro aesthetic
  int filter = g_config.linear_filtering ? GPU_LINEAR : GPU_NEAREST;
  C3D_TexSetFilter(&ctr_texture, filter, filter);
  C3D_TexBind(0, &ctr_texture);

  // Sample the texture where the uv coordinates ends where the original texture should end

  // uv coordinates start:
  // bottom-left corner : (0,0)
  // top-right corner   : (1,1)
  float u0 = 0.0f;
  float u1 = (float) g_draw_width / drawable_width;
  float v0 = 1.0f - (float) g_draw_height/ drawable_height;
  const float v1 = 1.0f;
  C3D_ImmDrawBegin(GPU_TRIANGLES);
    // First Triangle (Top)
    //  top left
    C3D_ImmSendAttrib(0.0f, 240.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u0, v1, 0.0f, 0.0f);
    //  bottom right
    C3D_ImmSendAttrib(400.0f, 0.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u1, v0, 0.0f, 0.0f);
    // top right
    C3D_ImmSendAttrib(400.0f, 240.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u1, v1, 0.0f, 0.0f);

    // Second triangle (Bottom)
    //  top left
    C3D_ImmSendAttrib(0.0f, 240.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u0, v1, 0.0f, 0.0f);
    //  bottom left
    C3D_ImmSendAttrib(0.0f, 0.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u0, v0, 0.0f, 0.0f);
    //  bottom right
    C3D_ImmSendAttrib(400.0f, 0.0f, 0.5f, 0.0f);
    C3D_ImmSendAttrib(u1, v0, 0.0f, 0.0f);
  C3D_ImmDrawEnd();

  linearFree(pixelbuffer);
  C3D_FrameEnd(0);
}

/*
 * Renderer vtable: function pointer struct that main.c uses to call into
 * this backend without knowing the concrete implementation. This pattern
 * allows swapping between Citro2D and other renderers (e.g., software) at
 * compile time or runtime.
 */
static const struct RendererFuncs kCitro3DRendererFuncs = {
  &Citro3DRenderer_Init,
  &Citro3DRenderer_Destroy,
  &Citro3DRenderer_BeginDraw,
  &Citro3DRenderer_EndDraw,
};

/*
 * Citro3DRenderer_Create - Public entry point to configure and register the Citro3D renderer.
 *
 * Parameters:
 *   funcs         - [out] Filled with the renderer vtable for the caller to use
 *
 * This is only needed to add the functions from our renderer into main.c
 */
void Citro3DRenderer_Create(struct RendererFuncs *funcs){
  *funcs = kCitro3DRendererFuncs;
}
