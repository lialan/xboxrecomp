/**
 * Execute the parts of the title's pushbuffer that produce visible pixels.
 *
 * The title builds NV2A commands in guest RAM and advances DMA_PUT; without
 * something consuming them the framebuffer stays whatever it was, which is how
 * a fully booted title renders a black screen. This walks the same command
 * stream nv2a_pb_scan.c surveys and carries out the subset that decides what is
 * on screen: which surface is being drawn into, and clearing it.
 *
 * It also rasterises geometry, but only the part that can be drawn honestly:
 * batches whose attribute 0 is already in screen space, flat-shaded, straight
 * into the same guest framebuffer the clear writes. Titles draw their UI, HUD
 * and 2D overlays that way, so it is the first geometry to appear. Batches that
 * need a vertex program executed are counted and skipped rather than drawn
 * somewhere wrong -- see raster_batch(). Texturing, depth and vertex programs
 * are still a renderer, not a command decoder; the upgrade path is the D3D11
 * translator in src/nv2a/nv2a_pgraph_d3d11.c.
 *
 * Everything this does not handle is counted and ranked by
 * nv2a_pb_exec_report(), so what remains is a list rather than a guess.
 *
 * Enabled with RECOMP_PB_EXEC. RECOMP_RASTER_TEST draws one known triangle
 * after every clear, which separates "the pixel path is broken" from "the title
 * has not given us any vertices". RECOMP_FB_DUMP=<prefix> writes the surface to
 * <prefix>NNN.bmp, so the result can be looked at without a display.
 */
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "kernel.h"   /* XBOX_CONTIG_BASE / XBOX_CONTIG_SIZE */
#include "xbox_memory_layout.h"   /* xbox_Nv2aFrameCounterFlip */
#include "nv2a_flip_hold.h"
#include "platform/host_time.h"   /* xbox_HostNowNs */
#include "nv2a_pb_defer.h"
/* The swizzle decoder the D3D8 layer already uses -- one implementation of
 * Morton order, not a second one that can disagree with it. */
#include "../d3d/d3d8_swizzle.h"
#include "nv2a_vsh_interp.h"
#include "nv2a_combiner.h"
#include "nv2a_backend.h"
#include "nv2a_check_span.h"
#if defined(_WIN32)
#include <windows.h>
#define NV_TLS __declspec(thread)
#else
#define NV_TLS __thread
#include <pthread.h>
#include <unistd.h>   /* sysconf: raster pool size */
#endif

extern ptrdiff_t xbox_GetMemoryOffset(void);
extern void xbox_FramebufferWindowSet(uint32_t fb_va, uint32_t pitch);
extern void xbox_FramebufferWindowSetAA(uint32_t sy);
extern uint32_t xbox_Nv2aFenceWordVa(void);
extern int nv2a_pb_dma_walk(void);   /* nv2a_pb_scan.c: RECOMP_PB_WALK=dma */
extern void xbox_FramebufferWindowStart(void);
extern uint32_t g_xbox_image_lo, g_xbox_image_hi;

/* Would writing this surface land on the title's own image?
 *
 * NV097_SET_SURFACE_COLOR_OFFSET is an offset within the colour DMA object,
 * not a guest virtual address, and this executor has always used it as one.
 * That is harmless while the two happen to agree and catastrophic when they do
 * not: the Xbox Dashboard names surface 0x00088000 at 1280x960x4, so clearing
 * it wrote 4.9 MB of opaque black from 0x00088000 to 0x00538000 -- straight
 * over its own code, its D3D context at 0x000BBFC0 and the register-block
 * pointer at 0x000BE2C4. The symptom was a title that submitted one perfect
 * frame and then spun forever in a pushbuffer-full loop, three layers away,
 * with every D3D global reading 0xFF000000: the clear colour.
 *
 * So refuse, and say so. Getting the address right needs the DMA object base
 * this ignores (NV097_SET_CONTEXT_DMA_COLOR); until that exists, writing
 * nothing is strictly better than writing over the guest, and a title that
 * cannot draw is easier to debug than one that has been overwritten.
 */
static int guest_span_ok(uint64_t addr, uint32_t bytes);

static int surface_hits_image(uint32_t base, uint32_t bytes)
{
    if (!bytes)
        return 0;
    /* The thread stacks sit just above the image. No surface lives there, so
     * a DMA offset that reads as a VA in that range is just as wrong as one
     * that lands on the image. */
    if (base < XBOX_HEAP_BASE && (uint64_t)base + bytes > XBOX_STACK_BASE)
        return 1;
    /* And anything that is not guest memory at all: a clear wrote to
     * 0xC532311B, an offset that names no memory the guest owns. */
    if (!guest_span_ok(base, bytes))
        return 1;
    if (!g_xbox_image_hi)
        return 0;
    return base < g_xbox_image_hi && base + bytes > g_xbox_image_lo;
}

/* Where a DMA-object offset actually lives.
 *
 * NV097_SET_SURFACE_COLOR_OFFSET is an offset inside the colour DMA object,
 * and for a framebuffer that object covers physical memory -- so the offset
 * is a physical address, not a guest VA. Those are the same number in this
 * runtime, which is why treating it as a VA works until it does not: on
 * hardware the image is mapped at VA 0x00010000 from arbitrary physical
 * pages, so a framebuffer at physical 0x84000 does not overlap it. Here it
 * would.
 *
 * The title tells us which it is by where it allocated. Half-Life 2's
 * framebuffer comes from MmAllocateContiguousMemory, which this runtime
 * serves from the window at XBOX_CONTIG_BASE, so physical P is visible at
 * XBOX_CONTIG_BASE + P -- clear of the image, and the same bytes the title's
 * own writes and the framebuffer window reach.
 *
 * So: use the offset as a VA when that is credible, and fall back to the
 * physical mirror exactly when it is not. Titles whose surfaces already sit
 * in ordinary RAM (Wreckless renders to the tiled alias of physical
 * 0x01954000) keep the first path and are unaffected.
 */
static uint32_t dma_resolve(uint32_t offset)
{
    extern uint32_t xbox_ContiguousAllocatedBytes(void);

    /* Did this runtime hand the offset out as contiguous memory? Then the
     * bytes live in the window, and that is not a guess: the arena is a bump
     * allocator from XBOX_CONTIG_BASE, so everything below its high-water
     * mark is memory some MmAllocateContiguousMemory call returned. The
     * title's own writes go through the window, so the executor's must too.
     *
     * Checking this BEFORE the image test is the whole point. The image test
     * only catches an offset that would land on the title's code, and whether
     * it does is an accident of where the image happens to end: Half-Life 2's
     * colour surface is physical 0x00A6C000, which clears the image by 700 KB.
     * So it looked like an ordinary VA, and the executor cleared 1.2 MB of
     * black straight through the guest heap -- which faulted the title three
     * frames later on a pointer that had been overwritten, while the real
     * framebuffer at 0x80A6C000 stayed untouched and the screen stayed black. */
    if (offset < xbox_ContiguousAllocatedBytes())
        return XBOX_CONTIG_BASE + offset;
    if (!surface_hits_image(offset, 1))
        return offset;
    if ((uint64_t)offset < XBOX_CONTIG_SIZE)
        return XBOX_CONTIG_BASE + offset;
    return offset;                         /* nothing better to offer */
}

static int surface_write_refused(uint32_t base, uint32_t bytes, const char *what)
{
    static int said;

    if (!surface_hits_image(base, bytes))
        return 0;
    if (!said) {
        said = 1;
        fprintf(stderr,
                "  [GPU] REFUSING to %s surface 0x%08X..0x%08X: that overlaps "
                "the loaded image (0x%08X..0x%08X), a thread stack, or is "
                "outside guest memory.\n"
                "  [GPU]   SET_SURFACE_COLOR_OFFSET is a DMA-object offset, not "
                "a guest VA, and this executor treats it as one. Writing here "
                "would destroy the title's own code and globals.\n",
                what, base, base + bytes, g_xbox_image_lo, g_xbox_image_hi);
        fflush(stderr);
    }
    return 1;
}

/* NV097 methods this executor acts on. */
/* Blending. The pair this title programs, read from its own pushbuffer
 * rather than guessed: BLEND_ENABLE written 1168 times and left on,
 * SFACTOR 0x0302 (SRC_ALPHA) and DFACTOR 0x0303 (ONE_MINUS_SRC_ALPHA).
 * ALPHA_TEST_ENABLE is written 390 times and left at zero, so this is
 * blending and not an alpha test. */
#define NV097_SET_BLEND_ENABLE            0x0304
#define NV097_SET_BLEND_FUNC_SFACTOR      0x0344
#define NV097_SET_BLEND_FUNC_DFACTOR      0x0348
#define NV_BLEND_SRC_ALPHA                0x0302
#define NV_BLEND_ONE_MINUS_SRC_ALPHA      0x0303
#define NV097_SET_BLEND_COLOR             0x034C
#define NV097_SET_BLEND_EQUATION          0x0350

#define NV097_SET_SURFACE_CLIP_HORIZONTAL 0x0200
#define NV097_SET_SURFACE_CLIP_VERTICAL   0x0204
#define NV097_SET_SURFACE_FORMAT          0x0208
#define NV097_SET_SURFACE_PITCH           0x020C
#define NV097_SET_SURFACE_COLOR_OFFSET    0x0210
#define NV097_SET_COLOR_CLEAR_VALUE       0x1D90
#define NV097_CLEAR_SURFACE               0x1D94
#define NV097_SET_VERTEX_DATA_ARRAY_OFFSET 0x1720   /* +i*4, 16 attributes */
#define NV097_SET_VERTEX_DATA_ARRAY_FORMAT 0x1760   /* +i*4 */
#define NV097_SET_BEGIN_END               0x17FC
#define NV097_SET_TEXTURE_OFFSET          0x1B00   /* +i*0x40 */
#define NV097_SET_TEXTURE_FORMAT          0x1B04
#define NV097_SET_TEXTURE_PALETTE         0x1B20   /* offset | size<<2 | dma */
#define NV097_SET_TEXTURE_ADDRESS         0x1B08
#define NV097_SET_TEXTURE_CONTROL1        0x1B10
#define NV097_SET_TEXTURE_IMAGE_RECT      0x1B1C
/* The buffer flip. A title double-buffers by telling the GPU which buffer
 * the CRTC reads and which it draws into, advancing the write index and
 * then stalling until the flip has happened. Ignoring these means the
 * stall never clears: Half-Life 2's loader submits its initialisation,
 * asks for a flip, and waits for it in a loop that makes no kernel calls
 * and burns no dispatch, which reads as a hang with no cause.
 *
 * The flip completes here at once, because there is no scanout to be in the
 * middle of; what the console's stall did to the title (wait for the vblank
 * the swap asked for) is the flip hold's job: FLIP_STALL arms it, and the
 * ack loop holds the next walk until the guest's vblank count allows the
 * flip (nv2a_flip_hold.h). The swap's interval comes from the NO_OPERATION
 * D3D pushes before it, software method 1. */
#define NV097_NO_OPERATION                0x0100
#define NV097_SET_FLIP_READ               0x0120
#define NV097_SET_FLIP_WRITE              0x0124
#define NV097_SET_FLIP_MODULO             0x0128
#define NV097_FLIP_INCREMENT_WRITE        0x012C
#define NV097_FLIP_STALL                  0x0130
#define NV097_ARRAY_ELEMENT16             0x1800
/* Draw a run of vertices straight out of the arrays, with no index list:
 * bits 0..23 are the first vertex, bits 24..31 the count minus one. It may
 * appear several times inside one BEGIN_END to draw a longer run. */
#define NV097_DRAW_ARRAYS                 0x1810
#define NV097_INLINE_ARRAY                0x1818
/* Immediate-mode vertices. SET_VERTEX3F/4F carry the position, and writing
 * its last component completes a vertex using whatever the SET_VERTEX_DATA*
 * registers currently hold for the other attributes. This is how Half-Life
 * 2's Xbox loader and the game's own 2D drawing submit every quad -- neither
 * uses INLINE_ARRAY -- so without these the executor saw SET_BEGIN_END pairs
 * with nothing attached and reported `draws 0` while a million and a half
 * textured quads a minute went past it. */
#define NV097_SET_VERTEX3F                0x1500   /* +0..0x08, 3 floats */
#define NV097_SET_VERTEX4F                0x1518   /* +0..0x0C, 4 floats */
#define NV097_SET_VERTEX_DATA2F_M         0x1880   /* + attr*8,  2 floats */
#define NV097_SET_VERTEX_DATA4F_M         0x1A00   /* + attr*16, 4 floats */
#define NV097_SET_VERTEX_DATA4UB          0x1940   /* + attr*4,  4 x u8 */
#define NV097_SET_VERTEX_DATA2S           0x1900   /* + attr*4,  2 x s16 */
#define NV097_SET_VERTEX_DATA4S_M         0x1980   /* + attr*8,  4 x s16 */

/* One immediate vertex, as this file packs it for the shared draw path:
 * position float4, diffuse D3DCOLOR, texcoord0 float2. */
/* An immediate-mode vertex: all 16 attributes as float4. */
#define IMM_VERTEX_DWORDS (NV_VERTEX_ATTRS * 4)

#define NV097_CLEAR_COLOR_MASK            0xF0   /* R,G,B,A bits */

/* One vertex attribute stream, as the title describes it. Attribute 0 is
 * position; the rest are colours, texture coordinates and so on. */
typedef struct {
    uint32_t offset;      /* guest address of element 0 */
    uint32_t type;        /* NV097 data type nibble */
    uint32_t size;        /* components per element */
    uint32_t stride;      /* bytes between elements */
} VertexAttr;

#define NV_VERTEX_ATTRS 16
#define NV_MAX_INDICES  65536
#define NV_MAX_INLINE   65536           /* dwords of INLINE_ARRAY per batch */

/* Texture stage 0, decoded from what the title programmed.
 *
 * Only stage 0: it is the only one the dashboard configures, and a stage
 * nothing writes to is a stage nothing can be sampled from. The rest arrive
 * as unhandled methods and are counted as such, which is how the next title
 * that needs them will say so. */
typedef struct {
    uint32_t offset;                    /* guest address of texel (0,0)  */
    uint32_t width, height;             /* from IMAGE_RECT               */
    uint32_t pitch;                     /* bytes per row, from CONTROL1  */
    uint32_t color;                     /* NV097 colour-format code      */
    uint32_t addr_u, addr_v;            /* wrap mode per axis            */
    uint32_t palette;                   /* guest address of the CLUT, P8 */
    uint32_t levels;                    /* mip levels, from FORMAT       */
    uint32_t filter;                    /* SET_TEXTURE_FILTER            */
    uint32_t border;                    /* SET_TEXTURE_BORDER_COLOR      */
    int      border_color;              /* FORMAT: BORDER reads `border` */
    int      cube;                      /* FORMAT: six faces, not one    */
    int      valid;
} Texture;

static struct {
    VertexAttr attr[NV_VERTEX_ATTRS];
    uint32_t   prim;                    /* SET_BEGIN_END parameter, 0 = ended */
    uint32_t   idx[NV_MAX_INDICES];     /* DRAW_ARRAYS starts are 24-bit */
    uint32_t   idx_count;
    /* INLINE_ARRAY payload: vertices written straight into the pushbuffer
     * instead of into a buffer the title points at. Same vertex format, a
     * different place to read them from. */
    uint32_t   inline_buf[NV_MAX_INLINE];
    uint32_t   inline_count;
    /* Current values of the immediate-mode attributes, and how many complete
     * vertices they have produced in this batch. */
    /* Immediate mode: every attribute's current value, as the SET_VERTEX
     * methods leave it. Writing attribute 0 (position) emits a vertex. */
    float      imm_attr[NV_VERTEX_ATTRS][4];
    uint16_t   imm_used;                /* attributes written since BEGIN */
    uint32_t   imm_count;
    int        inline_active;
    uint32_t   draws, verts, nonzero_draws;
    float      min_x, max_x, min_y, max_y;
    uint32_t color_offset, color_base, pitch, format;
    /* The surface the last batch actually drew into. A double-buffered title
     * has already pointed color_offset at the next buffer and cleared it by
     * the time the flip arrives, so dumping the current one dumps the frame
     * that has not been drawn yet -- which is how a correctly rendered
     * sequence came out as 12 black BMPs. */
    uint32_t drawn_offset;
    /* ...and the shape of that surface. A title also draws into small
     * render targets (Burnout 3: 128x128 shadow/reflection maps, pitch 512),
     * often after the main scene, so "last surface drawn" alone picked one of
     * those and read it with the framebuffer's pitch: horizontal noise. The
     * biggest surface drawn since the last flip is the one being presented. */
    uint32_t drawn_pitch, drawn_x, drawn_y, drawn_w, drawn_h, drawn_bpp;
    int drawn_stale;      /* set at a flip: the next draw starts a new frame */
    uint64_t pixels;
    uint32_t pixel_max;   /* brightest value any pixel write carried */
    uint32_t clip_x, clip_w, clip_y, clip_h;       /* real (anti-aliased) pixels */
    uint32_t clip_raw_h, clip_raw_v;    /* SET_SURFACE_CLIP_* as sent: logical */
    float    aa_sx, aa_sy;              /* anti-aliasing scale of the surface */
    uint32_t clear_color;
    uint32_t clears, unhandled_total;
    uint64_t regrun_words;           /* taken by nv2a_pb_exec_reg_run */
    uint32_t flip_read, flip_write, flip_modulo, flips;
    uint32_t tris_drawn, tris_skipped_offscreen, batches_untransformed;
    /* Why a batch came out flat. "Untextured" has two causes that look
     * identical on screen and want opposite fixes: the batch carried no
     * texture coordinates, or it did and the stage was not usable. */
    uint32_t batches_textured, batches_no_uv, batches_no_tex;
    uint32_t blend_enable, blend_sfactor, blend_dfactor;
    uint32_t blend_equation, blend_color;
    uint32_t color_mask;        /* SET_COLOR_MASK: A<<24 R<<16 G<<8 B */
    /* Visibility tests (D3D's Begin/EndVisibilityTest): pixels that pass the
     * depth test while counting is on, reported by GET_REPORT. */
    uint32_t zpass_enable, zpass_count, reports;
    uint32_t blend_pairs[16];   /* sfactor<<16 | dfactor seen, for the report */
    int blend_npairs;
    Texture  texs[4];                   /* one per texture stage */
    /* Register combiners and the per-pixel state around them. rc_seen: the
     * title has programmed the combiners, so they decide every pixel's
     * colour; until then the old "stage 0 texel * diffuse" stands in. */
    Nv2aCombiner rc;
    int      rc_seen;
    uint32_t clip_plane_mode;           /* SET_SHADER_CLIP_PLANE_MODE */
    uint32_t alpha_test, alpha_func, alpha_ref;
    uint32_t fog_enable, fog_mode, fog_color;
    float    fog_param[2];
    /* Vertex programs (nv2a_vsh_interp.c) and the depth buffer, which
     * together are what a 3D scene needs and a 2D one never used. */
    uint32_t xf_mode;                   /* TRANSFORM_EXECUTION_MODE: 2 = program */
    uint32_t batches_program, verts_program, tris_behind;
    /* Where program-path triangles go, so "nothing drew" has a reason. */
    uint32_t xf_degenerate, xf_offscreen, xf_drawn, xf_backend;
    uint64_t xf_depth_fail, xf_pixels;
    float xf_min[3], xf_max[3];
    uint32_t xf_fmt[16];  /* attribute formats seen: type | size<<4 | slot<<8 */
    int xf_nfmt, xf_seeded;
    uint32_t depth_test, depth_func, depth_mask;
    uint32_t zeta_offset, zstencil_clear;
    /* SET_CLEAR_RECT_HORIZONTAL / _VERTICAL (x0 | x1 << 16, inclusive):
     * the area CLEAR_SURFACE covers on a swizzled surface (clear_surface).
     * clear_rect_set: bit 0 horizontal, bit 1 vertical sent; the rect
     * applies once both have been. */
    uint32_t clear_rect_h, clear_rect_v;
    int clear_rect_set;
    /* Fixed-function transform: the composite matrix (world * view *
     * projection * viewport, as D3D uploads it) and whether the title has
     * sent one. The viewport offset is the constant-file entry c[59]. */
    float    composite[16];
    int      composite_set;
    uint32_t batches_ffp;
} s_gpu;

/* The last value written to every Kelvin method, as the GPU's register file
 * would hold it. State the executor does not model explicitly (lights,
 * material colours, cull and clip state handed to a back end) is read from
 * here. */
static uint32_t s_reg[0x2000 / 4];
static float reg_f(uint32_t method)
{
    float f;
    memcpy(&f, &s_reg[method / 4], 4);
    return f;
}

/* Where BACK_END_WRITE_SEMAPHORE_RELEASE lands; see nv2a_backend.h. */
static uint32_t s_sem_va;
static uint32_t (*s_sem_resolve)(void);
void nv2a_pb_set_semaphore_target(uint32_t guest_va) { s_sem_va = guest_va; }
void nv2a_pb_set_semaphore_resolver(uint32_t (*resolve)(void)) { s_sem_resolve = resolve; }

/* Unhandled methods, ranked. The interesting output is not that something was
 * skipped but which things dominate, because that is the order to implement
 * them in. */
#define PB_EXEC_MAX_UNHANDLED 2048
typedef struct { uint32_t method, count, last_param; } PbUnhandled;
static PbUnhandled s_unhandled[PB_EXEC_MAX_UNHANDLED];
static int s_unhandled_count;

/* Every texture-stage register, as the title last set it.
 * Texturing is not implemented yet; knowing which formats and sizes a title
 * actually programs is what decides which ones are worth implementing. */
#define NV_TEX_FIRST 0x1B00
#define NV_TEX_LAST  0x1BFC
static uint32_t s_tex_reg[(NV_TEX_LAST - NV_TEX_FIRST) / 4 + 1];
static uint8_t  s_tex_set[(NV_TEX_LAST - NV_TEX_FIRST) / 4 + 1];

/* Formats whose dimensions come from the format word and whose coordinates
 * arrive normalised, rather than from a pitch and SET_TEXTURE_IMAGE_RECT with
 * coordinates in texels. Swizzled and block-compressed are both in this group,
 * and every place that used to test only for swizzled needs the pair. */
static int tex_size_from_format(uint32_t fmt)
{
    return d3d8_format_is_swizzled(fmt) || d3d8_format_dxt_block_bytes(fmt);
}

static void tex_update_valid(Texture *t)
{
    t->valid = t->offset && t->width && t->height
            && (tex_size_from_format(t->color) || t->pitch);
}

static void record_tex_reg(uint32_t method, uint32_t param)
{
    s_tex_reg[(method - NV_TEX_FIRST) / 4] = param;
    s_tex_set[(method - NV_TEX_FIRST) / 4] = 1;
    /* A pitch is a linear texture's property. A swizzled one has no rows and
     * so no pitch, and requiring one here refused every swizzled texture --
     * which is nearly all of them, since swizzled is the Xbox default. That
     * left the title's own textures unsampled and every textured quad drawn in
     * flat vertex colour. */
    tex_update_valid(&s_gpu.texs[0]);
}

/* Every distinct texture a batch was drawn with, and how many batches used it.
 *
 * The per-draw verbose print shows the first few draws of the first frame,
 * which is enough to see that texturing works at all and not enough to answer
 * "is a font page ever bound". This is the same shape as the unhandled-method
 * table below it: a small set, ranked, printed with the rest of the report. */
#define PB_EXEC_MAX_TEXTURES 64
typedef struct {
    uint32_t offset, color, width, height, batches;
} PbTexUse;
static PbTexUse s_tex_use[PB_EXEC_MAX_TEXTURES];
static int s_tex_use_count;

/* Defined below, next to the sampler it goes through. */
static void dump_texture_bmp(uint32_t seq);

/* Repeat dumps are numbered from well past the first-use sequence, so a
 * listing sorts them after the textures they came from and no first-use file
 * is ever overwritten by one. */
#define TEX_DUMP_SEQ_BASE 1000u
#define TEX_DUMP_SEQ_MAX  40u

static void note_texture_use(void)
{
    int i;

    if (!s_gpu.texs[0].valid)
        return;
    for (i = 0; i < s_tex_use_count; i++) {
        if (s_tex_use[i].offset == s_gpu.texs[0].offset
         && s_tex_use[i].color  == s_gpu.texs[0].color) {
            s_tex_use[i].batches++;
            /* Dump a surface that is redrawn, every Nth time it is bound.
             *
             * First use alone cannot tell a decode error that is wrong in
             * every frame from one that accumulates across them. A block
             * transform that is wrong is wrong on its own, in the keyframe
             * as much as anywhere; motion compensation that is wrong starts
             * from a clean keyframe and smears further with each predicted
             * frame after it. In a single frame the two look identical, and
             * in a sequence they look nothing alike -- so the sequence is
             * what has to be captured.
             *
             * It belongs on this side of the return: a video surface keeps
             * one address for the whole film, so after the first frame it is
             * only ever found here, and the first-use dump below never fires
             * for it again. RECOMP_TEX_DUMP_EVERY=<n> sets the interval, and
             * RECOMP_TEX_DUMP still names the files. */
            {
                static int every = -1;
                static unsigned binds, seq;
                if (every < 0) {
                    const char *e = getenv("RECOMP_TEX_DUMP_EVERY");
                    every = e ? atoi(e) : 0;
                }
                if (every > 0 && ++binds % (unsigned)every == 0
                    && seq < TEX_DUMP_SEQ_MAX)
                    dump_texture_bmp(TEX_DUMP_SEQ_BASE + seq++);
            }
            return;
        }
    }
    if (s_tex_use_count < PB_EXEC_MAX_TEXTURES) {
        s_tex_use[s_tex_use_count].offset  = s_gpu.texs[0].offset;
        s_tex_use[s_tex_use_count].color   = s_gpu.texs[0].color;
        s_tex_use[s_tex_use_count].width   = s_gpu.texs[0].width;
        s_tex_use[s_tex_use_count].height  = s_gpu.texs[0].height;
        s_tex_use[s_tex_use_count].batches = 1;
        s_tex_use_count++;
        dump_texture_bmp((uint32_t)s_tex_use_count - 1);
    }
}

/* Slot + 1 of each method in s_unhandled: this runs for every method the
 * executor does not model, millions of times a second, so no search. The
 * report sorts s_unhandled and rebuilds the slots afterwards. */
static uint16_t s_unhandled_slot[0x2000 / 4];

static void note_unhandled(uint32_t method, uint32_t param)
{
    uint16_t *slot = &s_unhandled_slot[(method & 0x1FFC) / 4];

    s_gpu.unhandled_total++;
    if (*slot) {
        s_unhandled[*slot - 1].count++;
        s_unhandled[*slot - 1].last_param = param;
        return;
    }
    if (s_unhandled_count < PB_EXEC_MAX_UNHANDLED) {
        s_unhandled[s_unhandled_count].method = method;
        s_unhandled[s_unhandled_count].count = 1;
        s_unhandled[s_unhandled_count].last_param = param;
        s_unhandled_count++;
        *slot = (uint16_t)s_unhandled_count;
    }
}

/* Is [addr, addr + bytes) inside memory the guest owns? That is ordinary RAM
 * from 0, and the contiguous window at XBOX_CONTIG_BASE. The index of a vertex
 * comes from the title's pushbuffer, 32 bits of it, so after a desync it can
 * be anything; this is the one place every vertex read passes through. */
static int guest_span_ok(uint64_t addr, uint32_t bytes)
{
    uint64_t end = addr + bytes;

    if (end <= (uint64_t)XBOX_CONTIG_SIZE)
        return 1;
    return addr >= XBOX_CONTIG_BASE
        && end <= (uint64_t)XBOX_CONTIG_BASE + XBOX_CONTIG_SIZE;
}

/* Bytes one element of attribute `a` occupies, as fetch_attr reads it. */
static uint32_t attr_elem_bytes(const VertexAttr *a)
{
    uint32_t n = a->size < 4 ? a->size : 4;

    switch (a->type) {
    case 0: case 6: return 4;
    case 1: case 5: return 2u * n;
    case 4:         return n;
    default:        return 4u * n;
    }
}

/* Read attribute `a` of vertex `index` as floats. Only the float and the
 * normalised-byte types appear in practice; anything else returns 0 so a
 * caller sees a degenerate vertex rather than reading past the array. */
static const Nv2aRawGeometry *s_check_geometry; /* only while raw_check runs */

static int fetch_attr(const VertexAttr *a, uint32_t index, float out[4])
{
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    const uint8_t *p;
    uint32_t i;

    out[0] = out[1] = out[2] = 0.0f;
    out[3] = 1.0f;
    if (!a->size || !a->stride)
        return 0;
    if (s_check_geometry) {
        uint32_t slot;
        for (slot = 0; slot < NV_VERTEX_ATTRS; slot++)
            if (a == &s_gpu.attr[slot]) {
                const Nv2aAttrib *snap = &s_check_geometry->attr[slot];
                if (!snap->data) {
                    memcpy(out, snap->value, sizeof snap->value);
                    return 1;
                }
                if (index < s_check_geometry->min_index || index > s_check_geometry->max_index)
                    return 0;
                p = (const uint8_t *)snap->data
                  + (size_t)(index - s_check_geometry->min_index) * snap->stride;
                goto decode;
            }
    }
    if (s_gpu.inline_active) {
        /* The batch arrived as INLINE_ARRAY, so `offset` is a byte offset into
         * the buffered payload rather than a guest address -- and 0 is a legal
         * one there, which is why the offset test is on the other side of this
         * branch. */
        size_t at = (size_t)a->offset + (size_t)index * a->stride;
        if (at + 4 > (size_t)s_gpu.inline_count * 4)
            return 0;
        p = (const uint8_t *)s_gpu.inline_buf + at;
    } else {
        uint64_t at = (uint64_t)a->offset + (uint64_t)index * a->stride;

        if (!a->offset || !guest_span_ok(at, attr_elem_bytes(a)))
            return 0;
        p = mem + at;
    }

decode:
    switch (a->type) {
    case 0:                                  /* D3DCOLOR */
        /* A DWORD 0xAARRGGBB, so little-endian bytes are B,G,R,A -- not the
         * component order of every other format here. Returned as R,G,B,A so
         * callers need not know which format the title chose. */
        out[0] = (float)p[2] / 255.0f;
        out[1] = (float)p[1] / 255.0f;
        out[2] = (float)p[0] / 255.0f;
        out[3] = (float)p[3] / 255.0f;
        return 1;
    case 2:                                  /* float */
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = ((const float *)p)[i];
        return 1;
    case 4:                                  /* unsigned byte, normalised */
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = (float)p[i] / 255.0f;
        return 1;
    /* The formats 3D geometry uses and screen-space quads never did. */
    case 1:                                  /* signed short, normalised */
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = (float)((const int16_t *)p)[i] / 32767.0f;
        return 1;
    case 5:                                  /* signed short, as is */
        for (i = 0; i < a->size && i < 4; i++)
            out[i] = (float)((const int16_t *)p)[i];
        return 1;
    case 6: {                                /* packed 11:11:10 normal */
        uint32_t v = *(const uint32_t *)p;
        out[0] = (float)((int32_t)(v << 21) >> 21) / 1023.0f;
        out[1] = (float)((int32_t)(v << 10) >> 21) / 1023.0f;
        out[2] = (float)((int32_t)v >> 22) / 511.0f;
        return 1;
    }
    default:
        return 0;
    }
}

static uint32_t surface_bpp(void);

static void note_drawn(void)
{
    if (!s_gpu.drawn_stale && s_gpu.drawn_offset
        && s_gpu.clip_w * s_gpu.clip_h < s_gpu.drawn_w * s_gpu.drawn_h)
        return;
    s_gpu.drawn_stale = 0;
    s_gpu.drawn_offset = s_gpu.color_offset;
    s_gpu.drawn_pitch = s_gpu.pitch;
    s_gpu.drawn_bpp = surface_bpp();
    s_gpu.drawn_x = s_gpu.clip_x; s_gpu.drawn_y = s_gpu.clip_y;
    s_gpu.drawn_w = s_gpu.clip_w; s_gpu.drawn_h = s_gpu.clip_h;
}

static uint32_t surface_bpp(void)
{
    /* The surface format says it outright (NV097_SET_SURFACE_FORMAT_COLOR).
     * Deriving it from pitch / clip width -- the only way before -- is right
     * only while the clip spans the whole surface: Burnout 3 narrows the clip
     * to a 250-pixel window to draw its option values, 2560 / 250 came out as
     * 10 bytes a pixel, and every such text quad was refused. */
    switch (s_gpu.format & 0xF) {
    case 0x1: case 0x2: case 0x3: case 0xA:
        return 2;
    case 0x4: case 0x5: case 0x6: case 0x7: case 0x8:
        return 4;
    case 0x9:
        return 1;
    default:
        break;
    }
    /* The pitch and the clip width together give the pixel size, which is more
     * reliable than decoding the format field: the format's colour code is
     * only meaningful alongside a type the title also sets, while the pitch is
     * always exactly how many bytes a row occupies. */
    if (!s_gpu.clip_w)
        return 0;
    return s_gpu.pitch / s_gpu.clip_w;
}


/* Write the current surface out as a 24-bit BMP.
 *
 * A framebuffer window needs someone watching it. A file does not, which makes
 * this the only way to check what a title actually rendered on a machine you
 * are not sitting at -- and the only way to put a picture in a bug report.
 *
 * ponytail: bottom-up 24bpp BMP, no palette, no compression. That is the one
 * format every viewer reads and it is 30 lines; PNG would need a dependency.
 */
/* Set while RECOMP_FB_DUMP_FLIPS is dumping every flip: the report and
 * after-draw dumps stand down then, or they would put duplicate frames into
 * the sequence. */
static int s_flip_dumping;

static void dump_surface_bmp(void)
{
    const char *prefix = getenv("RECOMP_FB_DUMP");
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    int drawn = s_gpu.drawn_offset != 0;
    uint32_t offset = drawn ? s_gpu.drawn_offset : s_gpu.color_offset;
    uint32_t pitch = drawn ? s_gpu.drawn_pitch : s_gpu.pitch;
    uint32_t cx = drawn ? s_gpu.drawn_x : s_gpu.clip_x;
    uint32_t cy = drawn ? s_gpu.drawn_y : s_gpu.clip_y;
    static int seq;
    char path[512];
    uint32_t w = drawn ? s_gpu.drawn_w : s_gpu.clip_w;
    uint32_t h = drawn ? s_gpu.drawn_h : s_gpu.clip_h, y, x;
    uint32_t bpp = drawn ? s_gpu.drawn_bpp : surface_bpp();
    uint32_t row_bytes, pad, filesz;
    uint8_t hdr[54];
    FILE *f;

    if (!prefix || !w || !h || (bpp != 2 && bpp != 4) || !offset)
        return;

    row_bytes = w * 3;
    pad = (4 - (row_bytes & 3)) & 3;
    filesz = 54 + (row_bytes + pad) * h;

    snprintf(path, sizeof path, "%s%05d.bmp", prefix, seq++);
    f = fopen(path, "wb");
    if (!f)
        return;

    memset(hdr, 0, sizeof hdr);
    hdr[0] = 'B'; hdr[1] = 'M';
    memcpy(hdr + 2, &filesz, 4);
    hdr[10] = 54;
    hdr[14] = 40;
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    hdr[26] = 1;
    hdr[28] = 24;
    fwrite(hdr, 1, sizeof hdr, f);

    /* BMP rows run bottom-up. */
    for (y = h; y-- > 0; ) {
        const uint8_t *row = mem + dma_resolve(offset)
                           + (size_t)(cy + y) * pitch;
        for (x = 0; x < w; x++) {
            uint8_t bgr[3];
            if (bpp == 4) {
                uint32_t v = ((const uint32_t *)row)[cx + x];
                bgr[0] = (uint8_t)(v);
                bgr[1] = (uint8_t)(v >> 8);
                bgr[2] = (uint8_t)(v >> 16);
            } else {
                uint16_t v = ((const uint16_t *)row)[cx + x];
                bgr[0] = (uint8_t)(( v        & 0x1F) << 3);
                bgr[1] = (uint8_t)(((v >>  5) & 0x3F) << 2);
                bgr[2] = (uint8_t)(((v >> 11) & 0x1F) << 3);
            }
            fwrite(bgr, 1, 3, f);
        }
        if (pad) {
            static const uint8_t zero[3] = {0, 0, 0};
            fwrite(zero, 1, pad, f);
        }
    }
    fclose(f);
    if (seq == 1)
        fprintf(stderr, "  [GPU] framebuffer dump: %s (%ux%u from 0x%08X %ubpp)\n",
                path, w, h, s_gpu.color_offset, bpp);
}

/* Defined below, next to the rest of the rasteriser; the clear path uses it
 * for RECOMP_RASTER_TEST. */
static void raster_triangle(const float a[2], const float b[2],
                            const float c[2], uint32_t argb,
                            const float uv[3][2]);

/* The surface rectangle in real pixels.
 *
 * SET_SURFACE_CLIP_* is in logical pixels; with anti-aliasing on, the surface
 * is larger by the AA factor in SET_SURFACE_FORMAT bits 12-15 (0 = 1x1,
 * 1 = 2x1 "center corner 2", 2 = 2x2 "square offset 4"), and so are the
 * coordinates a vertex program or the composite matrix produces. X-Men
 * Legends renders its 640x480 menu into a 1280x960 surface (pitch 5120),
 * which read as an 8-bytes-per-pixel surface and drew nothing until this was
 * applied. */
static void surface_apply_clip(void)
{
    uint32_t aa = (s_gpu.format >> 12) & 0xF;
    uint32_t sx = aa ? 2 : 1, sy = aa == 2 ? 2 : 1;

    s_gpu.aa_sx = (float)sx;
    s_gpu.aa_sy = (float)sy;

    s_gpu.clip_x = (s_gpu.clip_raw_h & 0xFFFF) * sx;
    s_gpu.clip_w = ((s_gpu.clip_raw_h >> 16) & 0xFFFF) * sx;
    s_gpu.clip_y = (s_gpu.clip_raw_v & 0xFFFF) * sy;
    s_gpu.clip_h = ((s_gpu.clip_raw_v >> 16) & 0xFFFF) * sy;
}

/* ---- Render back end (nv2a_backend.h) ------------------------------- */

static const Nv2aBackend *s_backend;
static uint64_t s_script_flips;
uint64_t nv2a_backend_flip_count(void)
{
    return __atomic_load_n(&s_script_flips, __ATOMIC_RELAXED);
}

/* RECOMP_PROF=1: once a second, where the executor thread's time went --
 * transforming fixed-function and vertex-program batches on the CPU, clipping
 * and expanding their triangles, the back end's draw() and flip(), and the
 * raw (GPU-transformed) draws. Which of those dominates decides what to move
 * off the CPU next; guessing had it at texture hashing. */
static struct {
    int on;
    uint64_t start, ff, vp, clip, draw, raw, flip, batch, ext, metadata;
    uint32_t ff_n, vp_n, raw_n, draw_n, ext_n;
} s_prof = { .on = -1 };

static int prof_on(void)
{
    if (s_prof.on < 0) {
        const char *value = getenv("RECOMP_PROF");
        /* Preserve presence-style opt-in, but honor explicit disable. */
        s_prof.on = value && strcmp(value, "0") != 0;
    }
    return s_prof.on;
}

static void prof_flip(void)
{
    uint64_t now = xbox_HostNowNs(), dt;

    if (!s_prof.start) {
        s_prof.start = now;
        return;
    }
    dt = now - s_prof.start;
    if (dt < 1000000000ull)
        return;
    fprintf(stderr, "[PROF] %.2f s: batches %.0f ms | FF xf %.0f ms (%u) | VP xf %.0f ms (%u)"
            " | clip+expand %.0f ms | draw %.0f ms (%u) | raw %.0f ms (%u) | flip %.0f ms"
            " | VP extent %.1f ms (%u) | metadata vertex %.3f ms\n",
            dt / 1e9, s_prof.batch / 1e6, s_prof.ff / 1e6, s_prof.ff_n,
            s_prof.vp / 1e6, s_prof.vp_n, s_prof.clip / 1e6, s_prof.draw / 1e6,
            s_prof.draw_n, s_prof.raw / 1e6, s_prof.raw_n, s_prof.flip / 1e6,
            s_prof.ext / 1e6, s_prof.ext_n, s_prof.metadata / 1e6);
    memset(&s_prof, 0, sizeof s_prof);
    s_prof.on = 1;
    s_prof.start = now;
}

void nv2a_backend_register(const Nv2aBackend *backend)
{
    s_backend = nv2a_defer_wrap(backend);   /* RECOMP_PB_DECODE_THREAD */
}

static int backend_draws(void)
{
    return s_backend && s_backend->draw;
}

static int s_presented_ov;
static uint32_t s_presented_ov_va;

void nv2a_backend_presented_override(int on, uint32_t va)
{
    s_presented_ov_va = va;
    s_presented_ov = on;
}

uint32_t nv2a_backend_presented_va(void)
{
    uint32_t off = s_gpu.drawn_offset ? s_gpu.drawn_offset : s_gpu.color_offset;
    if (s_presented_ov)
        return s_presented_ov_va;
    return off ? dma_resolve(off) : 0;      /* as Nv2aSurface.color_va */
}

static void current_surface(Nv2aSurface *out)
{
    out->color_va        = dma_resolve(s_gpu.color_offset);
    out->width           = s_gpu.clip_w;
    out->height          = s_gpu.clip_h;
    out->pitch           = s_gpu.pitch;
    out->bytes_per_pixel = surface_bpp();
    out->aa_sx           = s_gpu.aa_sx > 1.5f ? 2 : 1;
    out->aa_sy           = s_gpu.aa_sy > 1.5f ? 2 : 1;
}

/* Render state in the NV2A's own values, gathered from what the executor
 * tracks and from the register mirror for what it does not (culling, the
 * depth range). */
static volatile uint32_t s_release_decoded;   /* nv2a_pb_exec_release_decoded, below */
static void current_render_state(Nv2aRenderState *r)
{
    r->release           = s_release_decoded;
    r->blend_enable      = s_gpu.blend_enable;
    r->blend_src         = s_gpu.blend_sfactor;
    r->blend_dst         = s_gpu.blend_dfactor;
    r->blend_eq          = s_gpu.blend_equation;
    r->blend_color       = s_gpu.blend_color;
    r->alpha_test_enable = s_gpu.alpha_test;
    r->alpha_func        = s_gpu.alpha_func;
    r->alpha_ref         = s_gpu.alpha_ref;
    r->depth_test_enable = s_gpu.depth_test;
    r->depth_func        = s_gpu.depth_func;
    r->depth_write       = s_gpu.depth_mask;
    r->color_mask        = s_gpu.color_mask;
    r->cull_enable       = s_reg[0x0308 / 4];        /* SET_CULL_FACE_ENABLE */
    r->cull_face         = s_reg[0x039C / 4];        /* SET_CULL_FACE */
    r->front_face        = s_reg[0x03A0 / 4];        /* SET_FRONT_FACE */
    r->clear_rect_h      = s_gpu.clear_rect_h;
    r->clear_rect_v      = s_gpu.clear_rect_v;
    r->clear_rect_set    = (uint32_t)s_gpu.clear_rect_set;
    r->zeta_pitch        = s_reg[NV097_SET_SURFACE_PITCH / 4] >> 16;
    r->surface_format    = s_gpu.format;
    r->zeta_va           = s_gpu.zeta_offset ? dma_resolve(s_gpu.zeta_offset) : 0;
    r->depth_min         = reg_f(0x0394);            /* SET_CLIP_MIN */
    r->depth_max         = reg_f(0x0398);            /* SET_CLIP_MAX */
    r->stencil_enable    = s_reg[0x032C / 4];        /* SET_STENCIL_TEST_ENABLE */
    r->stencil_write_mask = s_reg[0x0360 / 4];       /* SET_STENCIL_MASK */
    r->stencil_func      = s_reg[0x0364 / 4];        /* SET_STENCIL_FUNC */
    r->stencil_ref       = s_reg[0x0368 / 4];        /* SET_STENCIL_FUNC_REF */
    r->stencil_func_mask = s_reg[0x036C / 4];        /* SET_STENCIL_FUNC_MASK */
    r->stencil_fail      = s_reg[0x0370 / 4];        /* SET_STENCIL_OP_FAIL */
    r->stencil_zfail     = s_reg[0x0374 / 4];        /* SET_STENCIL_OP_ZFAIL */
    r->stencil_zpass     = s_reg[0x0378 / 4];        /* SET_STENCIL_OP_ZPASS */
}

static int sample_tex(const Texture *t, uint32_t face_offset,
                      uint32_t u, uint32_t v, uint32_t *argb);

/* Swizzled colour surfaces (SURFACE_FORMAT type 2, log2 width/height in bits
 * 16-19/24-27): render-to-texture. The pixel at (x, y) lives at the same
 * Morton offset a swizzled texture of that size uses, so the texture sampler
 * reads back what was drawn. Written row-major instead, every render target a
 * title samples later comes back scrambled -- SSX 3 draws six 128x128 rider
 * shadow maps per frame and projects them onto the snow. s_swz_* are set with
 * the surface, before the batch's pixels. RECOMP_SWIZZLED_RT=0 writes
 * row-major. */
static int s_swz_on;
static uint32_t s_swz_mx, s_swz_my;

static void surface_swizzle_update(void)
{
    static int enabled = -1;
    if (enabled < 0) {
        const char *e = getenv("RECOMP_SWIZZLED_RT");
        enabled = !(e && e[0] == '0');
    }
    s_swz_on = enabled && ((s_gpu.format >> 8) & 0xF) == 2;
    if (s_swz_on)
        xbox_swizzle_masks(1u << ((s_gpu.format >> 16) & 0xF),
                           1u << ((s_gpu.format >> 24) & 0xF),
                           &s_swz_mx, &s_swz_my);
}

static void clear_surface(uint32_t param)
{
    uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset();
    uint32_t bpp = surface_bpp();
    uint32_t y, x;

    /* A back end clears colour and/or depth/stencil itself (flags are the
     * CLEAR_SURFACE bits: Z 0x1, stencil 0x2, colour 0xF0). */
    if (s_backend && s_backend->clear) {
        Nv2aSurface surf;
        Nv2aRenderState rs;

        if (!s_gpu.color_offset || !s_gpu.pitch || !s_gpu.clip_h || bpp == 0)
            return;
        current_surface(&surf);
        current_render_state(&rs);
        s_backend->clear(&surf, &rs, param, s_gpu.clear_color,
                         s_gpu.zstencil_clear);
        s_gpu.clears++;
        return;
    }
    if (!(param & NV097_CLEAR_COLOR_MASK))
        return;                            /* depth/stencil only */
    if (!s_gpu.color_offset || !s_gpu.pitch || !s_gpu.clip_h || bpp == 0)
        return;
    {
        uint32_t base = dma_resolve(s_gpu.color_offset);
        if (surface_write_refused(base,
                                  (s_gpu.clip_y + s_gpu.clip_h) * s_gpu.pitch,
                                  "clear"))
            return;
        s_gpu.color_base = base;
    }

    surface_swizzle_update();
    if (s_swz_on) {
        /* The clear covers CLEAR_RECT, not the surface clip: SSX 3 clears
         * its 128x128 shadow maps whole but draws them through a 124x124
         * clip, and samples them clamped -- the ring the clip leaves must be
         * the clear colour, or everything outside a shadow is dark. */
        uint8_t *base = mem + s_gpu.color_base;
        uint32_t sw = 1u << ((s_gpu.format >> 16) & 0xF);
        uint32_t sh = 1u << ((s_gpu.format >> 24) & 0xF);
        uint32_t x0 = s_gpu.clip_x, x1 = s_gpu.clip_x + s_gpu.clip_w;
        uint32_t y0 = s_gpu.clip_y, y1 = s_gpu.clip_y + s_gpu.clip_h;
        uint16_t v16 = (uint16_t)(((s_gpu.clear_color >> 8) & 0xF800)
                                | ((s_gpu.clear_color >> 5) & 0x07E0)
                                | ((s_gpu.clear_color >> 3) & 0x001F));
        if ((s_gpu.clear_rect_set & 3) == 3) {
            x0 = s_gpu.clear_rect_h & 0xFFFF; x1 = (s_gpu.clear_rect_h >> 16) + 1;
            y0 = s_gpu.clear_rect_v & 0xFFFF; y1 = (s_gpu.clear_rect_v >> 16) + 1;
        }
        if (x1 > sw) x1 = sw;
        if (y1 > sh) y1 = sh;
        for (y = y0; y < y1; y++)
            for (x = x0; x < x1; x++) {
                size_t i = swizzle_deposit(x, s_swz_mx) | swizzle_deposit(y, s_swz_my);
                if (bpp == 4)
                    ((uint32_t *)base)[i] = s_gpu.clear_color;
                else if (bpp == 2)
                    ((uint16_t *)base)[i] = v16;
            }
    } else
    for (y = 0; y < s_gpu.clip_h; y++) {
        uint8_t *row = mem + s_gpu.color_base
                     + (size_t)(s_gpu.clip_y + y) * s_gpu.pitch;
        if (bpp == 4) {
            uint32_t *p = (uint32_t *)row + s_gpu.clip_x;
            for (x = 0; x < s_gpu.clip_w; x++)
                p[x] = s_gpu.clear_color;
        } else if (bpp == 2) {
            /* The clear value is always given as A8R8G8B8; a 16-bit surface
             * takes the same colour reduced to 5:6:5. */
            uint16_t v = (uint16_t)(((s_gpu.clear_color >> 8) & 0xF800)
                                  | ((s_gpu.clear_color >> 5) & 0x07E0)
                                  | ((s_gpu.clear_color >> 3) & 0x001F));
            uint16_t *p = (uint16_t *)row + s_gpu.clip_x;
            for (x = 0; x < s_gpu.clip_w; x++)
                p[x] = v;
        }
    }
    s_gpu.clears++;
    /* Progress markers, interleaved with everything else in the log. The
     * summary says drawing stopped; only a marker next to the surrounding
     * activity says what the title was doing when it stopped. */
    if ((s_gpu.clears % 100) == 0)
        fprintf(stderr, "  [GPU] clear #%u\n", s_gpu.clears);
    /* Distinct clear colours actually used. "Cleared to black" and "the clear
     * never ran" look identical in the framebuffer, and only one of them is a
     * bug -- so record what was asked for, not just how often. */
    {
        static uint32_t seen[8];
        static int n;
        int i;
        for (i = 0; i < n; i++)
            if (seen[i] == s_gpu.clear_color) break;
        if (i == n && n < 8) {
            seen[n++] = s_gpu.clear_color;
            fprintf(stderr, "  [GPU] clear colour 0x%08X -> surface 0x%08X"
                            " (%ubpp)\n",
                    s_gpu.clear_color, s_gpu.color_offset, surface_bpp());
        }
    }

    /* Prove the pixel path end to end, independent of whether the title has
     * given us any geometry yet.
     *
     * "Nothing on screen" has three very different causes -- the surface
     * address or pitch is wrong, the rasteriser is broken, or the title's
     * vertex buffers are empty -- and they are indistinguishable from a black
     * window. RECOMP_RASTER_TEST draws one known triangle into the surface
     * just cleared, so a visible triangle rules out the first two and leaves
     * only the third. On Wreckless it is the third: attribute 0 decodes
     * correctly (float, size 2, stride 16) and the buffer it points at stays
     * zero.
     *
     * ponytail: bring-up aid, not a feature. It costs one branch per clear. */
    static int raster_test = -1;
    if (raster_test < 0)
        raster_test = getenv("RECOMP_RASTER_TEST") != NULL;
    if (raster_test) {
        static int announced;
        /* Every clear, not once: the title clears each frame and double-buffers,
         * so a triangle drawn a single time is erased before anyone sees it. */
        if (s_gpu.clip_w && s_gpu.clip_h) {
            float a[2], b[2], c[2];
            a[0] = s_gpu.clip_w * 0.5f; a[1] = s_gpu.clip_h * 0.15f;
            b[0] = s_gpu.clip_w * 0.85f; b[1] = s_gpu.clip_h * 0.85f;
            c[0] = s_gpu.clip_w * 0.15f; c[1] = s_gpu.clip_h * 0.85f;
            raster_triangle(a, b, c, 0xFFFF00FFu, NULL);  /* magenta: never a clear colour */
            if (announced++ == 0)
            fprintf(stderr, "  [GPU] raster self-test: triangle (%.0f,%.0f)"
                            " (%.0f,%.0f) (%.0f,%.0f) into 0x%08X %ubpp\n",
                    a[0], a[1], b[0], b[1], c[0], c[1],
                    s_gpu.color_offset, surface_bpp());
        }
    }

    /* Show the surface actually being drawn into. A title that double-buffers
     * renders into the back buffer, so following AvSetDisplayMode's address
     * would show the one nothing is writing. */
    /* The window has to read where the pixels actually are, which is the
     * resolved address rather than the DMA-object offset. */
    /* Only until the title flips. Following the draw surface on every scan
     * shows the buffer being written right now, half a frame at a time; past
     * the first flip the window is repointed at the finished one instead. */
    if (s_gpu.flips == 0) {
        xbox_FramebufferWindowSet(dma_resolve(s_gpu.color_offset), s_gpu.pitch);
        xbox_FramebufferWindowSetAA(s_gpu.aa_sy > 1.5f ? 2 : 1);
    }

    /* And open the window, rather than waiting for AvSetDisplayMode to do it.
     *
     * That was the only caller, so a title which draws before setting a display
     * mode -- or never sets one at all -- got no window however much it
     * rendered. The Xbox Dashboard clears a 1280x960 surface at 0x00088000 on
     * its first frame and had not called AvSetDisplayMode by then, so
     * RECOMP_FB_WINDOW=1 was set, the executor knew the address and the pitch,
     * and nothing appeared.
     *
     * Here is the better trigger anyway: this runs when a surface address is
     * known to be real, because a clear just used it. Idempotent and gated on
     * RECOMP_FB_WINDOW, so the cost is one interlocked compare per clear. */
    xbox_FramebufferWindowStart();
}


/* ── Rasteriser ──────────────────────────────────────────────────────────
 *
 * Fills triangles straight into the guest framebuffer, the same memory
 * clear_surface() writes and the framebuffer window already shows. That is the
 * whole reason it is done on the CPU rather than through D3D: nothing new has
 * to be plumbed for the result to be visible.
 *
 * ponytail: flat-shaded, no depth buffer, no texturing, no perspective
 * correction, and only batches whose attribute 0 is already in screen space.
 * A title running a vertex program hands over object-space positions that mean
 * nothing without executing the program, so those batches are counted and
 * skipped rather than drawn somewhere wrong. Upgrade path is the D3D11
 * translator in src/nv2a/nv2a_pgraph_d3d11.c once vertex programs are
 * translated; this exists to get the first geometry on screen for every title,
 * which in practice is UI, HUD and 2D overlays -- all pre-transformed.
 */

/* One texel, in the title's own format.
 *
 * The codes are the NV097 colour field, which is the Xbox D3DFMT_ enum --
 * src/d3d/d3d8_xbox.h is the table, and it is the table to check against
 * rather than recollection: 0x1E is LIN_X8R8G8B8 and not, as this first read
 * it, a byte-reversed BGRA. Getting that one wrong turned an opaque black
 * render target into a screen of pure blue, which is the kind of wrong that
 * looks like content.
 *
 * Only the linear (LIN_) formats are read. A swizzled texture stores its
 * texels in Morton order rather than in rows, so reading one as if it had a
 * pitch does not give a slightly wrong colour, it gives a different image --
 * and inventing that image is exactly what this is not for. An unsupported
 * format samples nothing and the caller keeps the vertex colour, which is
 * visibly wrong rather than quietly wrong.
 *
 * ponytail: nearest texel, no filtering, whatever SET_TEXTURE_FILTER asked
 * for. Bilinear when a title's output actually depends on it.
 */
/* Off the edge of the texture, the way the title asked for.
 *
 * Refusing to sample instead is not neutral: it hands the caller back the
 * vertex colour, so a pass whose coordinates reach the last texel by half a
 * texel gets a bright line down the edge of the screen. The dashboard's
 * resolve does exactly that -- its last column and last row, 1119 pixels of
 * white on a black frame, from a rounding step at the boundary.
 */
static uint32_t wrap_coord(uint32_t c, uint32_t size, uint32_t mode)
{
    /* Coordinates are signed: a bilinear tap one texel left of or above
     * texel 0 is -1, which must wrap to the far edge or clamp to 0 -- as an
     * unsigned value it clamped to the far edge instead. */
    int32_t sc = (int32_t)c, n = (int32_t)size;
    if (!size)
        return 0;
    if (mode == 1)                         /* wrap */
        return (uint32_t)(((sc % n) + n) % n);
    if (mode == 2) {                       /* mirror */
        int32_t m = ((sc % (2 * n)) + 2 * n) % (2 * n);
        return (uint32_t)(m < n ? m : 2 * n - 1 - m);
    }
    return sc < 0 ? 0u : (sc >= n ? size - 1 : c);   /* clamp, and the rest */
}

static uint32_t expand(uint32_t v, uint32_t bits)
{
    return d3d8_expand_channel(v, bits);
}

/* The linear format that decodes the same texels as a swizzled one.
 *
 * Swizzling changes where a texel lives, not what it says: A8R8G8B8 (0x06) and
 * LIN_A8R8G8B8 (0x12) are the same four bytes in the same order. So the whole
 * difference is the address calculation, and one of those lets every format
 * below serve both. Pairs read off the table in d3d8_xbox.h rather than
 * recalled -- the comment above this one is about getting exactly that wrong. */
static uint32_t linear_twin(uint32_t fmt)
{
    switch (fmt) {
    case 0x00: return 0x13;                /* L8        -> LIN_L8        */
    case 0x02: return 0x10;                /* A1R5G5B5  -> LIN_A1R5G5B5  */
    case 0x03: return 0x1C;                /* X1R5G5B5  -> LIN_X1R5G5B5  */
    case 0x04: return 0x1D;                /* A4R4G4B4  -> LIN_A4R4G4B4  */
    case 0x05: return 0x11;                /* R5G6B5    -> LIN_R5G6B5    */
    case 0x06: return 0x12;                /* A8R8G8B8  -> LIN_A8R8G8B8  */
    case 0x07: return 0x1E;                /* X8R8G8B8  -> LIN_X8R8G8B8  */
    case 0x19: return 0x1F;                /* A8        -> LIN_A8        */
    default:   return fmt;                 /* already linear, or unhandled */
    }
}

static int decode_texel(const uint8_t *mem, const uint8_t *p, uint32_t u,
                        uint32_t fmt, uint32_t palette, uint32_t *argb)
{
    switch (fmt) {

    /* 32-bit, alpha-red-green-blue in the dword. */
    case 0x12:                                      /* LIN_A8R8G8B8 */
        *argb = ((const uint32_t *)p)[u];
        return 1;
    case 0x1E:                                      /* LIN_X8R8G8B8 */
        *argb = ((const uint32_t *)p)[u] | 0xFF000000u;
        return 1;

    /* 8-bit palette index, swizzled. Burnout 3 draws its logo and frontend
     * header art this way; without a case every such quad came out as the
     * unsupported-format fill, a white box where the logo should be. */
    case 0x0B:                                      /* SZ_I8_A8R8G8B8 */
        if (!palette)
            return 0;
        *argb = ((const uint32_t *)(mem + palette))[p[u]];
        return 1;

    /* 32-bit, other channel orders. The name gives the byte order from the
     * top of the dword down, so each is a permutation of the same four. */
    case 0x3F: {                                    /* LIN_A8B8G8R8 */
        uint32_t t = ((const uint32_t *)p)[u];
        *argb = (t & 0xFF00FF00u) | ((t & 0xFF) << 16) | ((t >> 16) & 0xFF);
        return 1;
    }
    case 0x40: {                                    /* LIN_B8G8R8A8 */
        uint32_t t = ((const uint32_t *)p)[u];
        *argb = ((t & 0xFFu) << 24)                 /* A, from the bottom */
              | (((t >>  8) & 0xFFu) << 16)         /* R */
              | (((t >> 16) & 0xFFu) <<  8)         /* G */
              |  ((t >> 24) & 0xFFu);               /* B, from the top */
        return 1;
    }
    case 0x41: {                                    /* LIN_R8G8B8A8 */
        uint32_t t = ((const uint32_t *)p)[u];
        *argb = ((t & 0xFFu) << 24) | (t >> 8);
        return 1;
    }

    /* 16-bit. */
    case 0x10: {                                    /* LIN_A1R5G5B5 */
        uint32_t t = ((const uint16_t *)p)[u];
        *argb = ((t & 0x8000u) ? 0xFF000000u : 0u)
              | (expand((t >> 10) & 0x1F, 5) << 16)
              | (expand((t >>  5) & 0x1F, 5) <<  8)
              |  expand( t        & 0x1F, 5);
        return 1;
    }
    case 0x1C: {                                    /* LIN_X1R5G5B5 */
        uint32_t t = ((const uint16_t *)p)[u];
        *argb = 0xFF000000u
              | (expand((t >> 10) & 0x1F, 5) << 16)
              | (expand((t >>  5) & 0x1F, 5) <<  8)
              |  expand( t        & 0x1F, 5);
        return 1;
    }
    case 0x11: {                                    /* LIN_R5G6B5 */
        uint32_t t = ((const uint16_t *)p)[u];
        *argb = 0xFF000000u
              | (expand((t >> 11) & 0x1F, 5) << 16)
              | (expand((t >>  5) & 0x3F, 6) <<  8)
              |  expand( t        & 0x1F, 5);
        return 1;
    }
    case 0x1D: {                                    /* LIN_A4R4G4B4 */
        uint32_t t = ((const uint16_t *)p)[u];
        *argb = (expand((t >> 12) & 0x0F, 4) << 24)
              | (expand((t >>  8) & 0x0F, 4) << 16)
              | (expand((t >>  4) & 0x0F, 4) <<  8)
              |  expand( t        & 0x0F, 4);
        return 1;
    }

    /* 8-bit. */
    case 0x13: {                                    /* LIN_L8 */
        uint32_t t = p[u];
        *argb = 0xFF000000u | (t << 16) | (t << 8) | t;
        return 1;
    }
    case 0x1F:                                      /* LIN_A8 */
        *argb = ((uint32_t)p[u] << 24) | 0x00FFFFFFu;
        return 1;

    /* 4:2:2 packed YUV, two texels per four bytes.
     *
     * This is how a title hands over a decoded video frame, and without it
     * the frame falls through to `default` -- which returns 0, so the caller
     * paints the quad's vertex colour and the movie is a flat rectangle.
     *
     * The chroma pair is shared between an even texel and the one after it,
     * so the group is found by masking the bottom bit of the index. BT.601,
     * the same coefficients the D3D8 upload path converts with, so the two
     * paths agree rather than each having its own idea of the colour. */
    case 0x24:                                      /* LC_CR8YB8CB8YA8, YUY2 */
    case 0x25: {                                    /* LC_YB8CR8YA8CB8, UYVY */
        uint32_t yoff = (fmt == 0x24) ? 0u : 1u;
        const uint8_t *g = p + (size_t)(u & ~1u) * 2;
        int c  = (int)g[(u & 1u) ? 2 + yoff : yoff] - 16;
        int cu = (int)g[1 - yoff] - 128;
        int cv = (int)g[3 - yoff] - 128;
        int r = (298 * c + 409 * cv + 128) >> 8;
        int gg = (298 * c - 100 * cu - 208 * cv + 128) >> 8;
        int b = (298 * c + 516 * cu + 128) >> 8;
        if (r < 0) r = 0;
        if (r > 255) r = 255;
        if (gg < 0) gg = 0;
        if (gg > 255) gg = 255;
        if (b < 0) b = 0;
        if (b > 255) b = 255;
        *argb = 0xFF000000u | ((uint32_t)r << 16) | ((uint32_t)gg << 8)
              | (uint32_t)b;
        return 1;
    }

    default:
        return 0;
    }
}

/* Sample texel (u, v) of stage texture `t`; `face` offsets a cube map. */
static int sample_tex(const Texture *t, uint32_t face_offset,
                      uint32_t u, uint32_t v, uint32_t *argb)
{
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    const uint8_t *p;
    uint32_t fmt, base = t->offset + face_offset;

    if (!t->valid)
        return 0;
    /* BORDER (4) with FORMAT's border source set to "colour": texels outside
     * the image read SET_TEXTURE_BORDER_COLOR. Projected shadow maps rely on
     * it -- clamped instead, everything outside the projection takes the
     * edge texel and the shadow's frustum is drawn as a dark wedge.
     * (Coordinates are signed in unsigned: a negative one is >= the size.) */
    if (t->border_color
        && ((t->addr_u == 4 && u >= t->width) || (t->addr_v == 4 && v >= t->height))) {
        *argb = t->border;
        return 1;
    }
    u = wrap_coord(u, t->width,  t->addr_u);
    v = wrap_coord(v, t->height, t->addr_v);

    fmt = t->color;
    if (d3d8_format_dxt_block_bytes(fmt)) {
        /* Decoded blocks, direct-mapped by address. Every texel of a DXT
         * texture decodes its whole 4x4 block, and bilinear reads four
         * neighbours that nearly always share one -- this was a tenth of
         * the executor's time. Keyed on the block's bytes as well as its
         * address, so a texture rewritten in place (a render target reused,
         * a streamed mip) never returns stale texels.
         * ponytail: single-threaded executor, so a plain static table. */
        static NV_TLS struct { uintptr_t key; uint32_t fmt; uint64_t raw[2];
                        uint32_t px[16]; } cache[4096];
        uint32_t bb = d3d8_format_dxt_block_bytes(fmt);
        uint32_t bx = u >> 2, by = v >> 2, bw = (t->width + 3) >> 2;
        const uint8_t *blk = mem + base + ((size_t)by * bw + bx) * bb;
        uintptr_t key = (uintptr_t)blk;
        size_t slot = ((key / bb) ^ (key >> 16)) & 4095;
        uint64_t raw[2] = {0, 0};
        memcpy(raw, blk, bb);
        if (cache[slot].key != key || cache[slot].fmt != fmt
            || cache[slot].raw[0] != raw[0] || cache[slot].raw[1] != raw[1]) {
            uint32_t i;
            for (i = 0; i < 16; i++)
                d3d8_dxt_decode_texel(mem + base, fmt, bx * 4 + (i & 3),
                                      by * 4 + (i >> 2), t->width,
                                      &cache[slot].px[i]);
            cache[slot].key = key;
            cache[slot].fmt = fmt;
            cache[slot].raw[0] = raw[0];
            cache[slot].raw[1] = raw[1];
        }
        *argb = cache[slot].px[(v & 3) * 4 + (u & 3)];
        return 1;
    }
    if (d3d8_format_is_swizzled(fmt)) {
        /* Morton order: a texel's index is interleaved from x and y instead of
         * v*pitch + u, so index from the base of the image. The switch below
         * casts to each format's own width, which makes that index a texel
         * index for every one of them. */
        fmt = linear_twin(fmt);
        p = mem + base;
        u = swizzle_offset(u, v, t->width, t->height);
    } else {
        p = mem + base + (size_t)v * t->pitch;
    }

    return decode_texel(mem, p, u, fmt, t->palette, argb);
}

int nv2a_backend_decode_texture(const Nv2aTexture *tex, uint32_t *argb_out)
{
    /* Its own Texture, not stage 0's: under RECOMP_PB_DECODE_THREAD the back
     * end calls this from the submission thread while the executor decodes. */
    Texture t;
    uint32_t x, y;

    memset(&t, 0, sizeof t);
    t.offset = tex->offset;
    t.width  = tex->width;
    t.height = tex->height;
    t.pitch  = tex->pitch;
    t.color  = tex->color;
    t.addr_u = 3;
    t.addr_v = 3;
    t.palette = tex->palette;   /* P8's CLUT; 0 fails a P8 decode */
    t.levels = 1;
    t.valid  = 1;
    if (!d3d8_format_dxt_block_bytes(tex->color)) {
        const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
        int swizzled = d3d8_format_is_swizzled(tex->color);
        uint32_t fmt = swizzled ? linear_twin(tex->color) : tex->color;
        uint32_t mx = 0, my = 0, oy = 0;
        if (swizzled) xbox_swizzle_masks(tex->width, tex->height, &mx, &my);
        /* These formats already have the decoder's native ARGB word layout.
         * Select the format once instead of dispatching once per texel. */
        if (fmt == 0x12 || fmt == 0x1e) {
            uint32_t alpha = fmt == 0x1e ? 0xff000000u : 0;
            for (y = 0; y < tex->height; y++) {
                const uint8_t *row = mem + tex->offset + (swizzled ? 0 : (size_t)y * tex->pitch);
                uint32_t ox = 0;
                for (x = 0; x < tex->width; x++) {
                    uint32_t pixel, at = swizzled ? (ox | oy) : x;
                    memcpy(&pixel, row + (size_t)at * 4, sizeof pixel);
                    argb_out[(size_t)y * tex->width + x] = pixel | alpha;
                    ox = (ox - mx) & mx;
                }
                oy = (oy - my) & my;
            }
            return 1;
        }
        /* Bulk uploads visit only in-bounds texels. Hoist immutable format,
         * memory and layout state; walk Morton bits with the same masked
         * increment used by xbox_unswizzle, including rectangular mips. */
        for (y = 0; y < tex->height; y++) {
            const uint8_t *row = mem + tex->offset + (swizzled ? 0 : (size_t)y * tex->pitch);
            uint32_t ox = 0;
            for (x = 0; x < tex->width; x++) {
                if (!decode_texel(mem, row, swizzled ? (ox | oy) : x,
                                  fmt, tex->palette, &argb_out[(size_t)y * tex->width + x]))
                    return 0;
                ox = (ox - mx) & mx;
            }
            oy = (oy - my) & my;
        }
        return 1;
    }
    for (y = 0; y < tex->height; y++)
        for (x = 0; x < tex->width; x++)
            if (!sample_tex(&t, 0, x, y, &argb_out[(size_t)y * tex->width + x]))
                return 0;
    return 1;
}


static int sample_texture(uint32_t u, uint32_t v, uint32_t *argb)
{
    return sample_tex(&s_gpu.texs[0], 0, u, v, argb);
}

/* Write a bound texture out as a BMP, through the sampler rather than around it.
 *
 * "Which texture is this" is not answerable from an address and a format, and
 * it is the question behind most of the ones that matter -- is that a font
 * page or an icon atlas, did the swizzle decode, is the alpha inverted. Going
 * through sample_texture means the file shows exactly what the rasteriser
 * sees, so a decode bug appears here rather than only as a wrong-looking
 * triangle.
 *
 * ponytail: RGB only, alpha dropped. A glyph page is alpha and would come out
 * black, so alpha is composited onto mid-grey to stay legible; that is a
 * viewing choice, not a decode. One file per distinct texture, first use only.
 */
static void dump_texture_bmp(uint32_t seq)
{
    const char *prefix = getenv("RECOMP_TEX_DUMP");
    uint32_t w = s_gpu.texs[0].width, h = s_gpu.texs[0].height, x, y;
    uint32_t row_bytes, pad, filesz;
    uint8_t hdr[54];
    char path[512];
    FILE *f;

    if (!prefix || !w || !h || w > 4096 || h > 4096)
        return;
    row_bytes = w * 3;
    pad = (4 - (row_bytes & 3)) & 3;
    filesz = 54 + (row_bytes + pad) * h;

    snprintf(path, sizeof path, "%s%02u_%08X_fmt%02X.bmp",
             prefix, seq, s_gpu.texs[0].offset, s_gpu.texs[0].color);
    f = fopen(path, "wb");
    if (!f)
        return;
    memset(hdr, 0, sizeof hdr);
    hdr[0] = 'B'; hdr[1] = 'M';
    memcpy(hdr + 2, &filesz, 4);
    hdr[10] = 54; hdr[14] = 40;
    memcpy(hdr + 18, &w, 4);
    memcpy(hdr + 22, &h, 4);
    hdr[26] = 1; hdr[28] = 24;
    fwrite(hdr, 1, sizeof hdr, f);

    for (y = 0; y < h; y++) {
        for (x = 0; x < w; x++) {
            uint32_t argb = 0, a;
            uint8_t px[3];
            if (!sample_texture(x, h - 1 - y, &argb))
                argb = 0;
            a = (argb >> 24) & 0xFFu;
            /* over mid-grey, so an alpha-only page is visible either way */
            px[0] = (uint8_t)(((argb & 0xFFu) * a + 128u * (255u - a)) / 255u);
            px[1] = (uint8_t)((((argb >> 8) & 0xFFu) * a + 128u * (255u - a)) / 255u);
            px[2] = (uint8_t)((((argb >> 16) & 0xFFu) * a + 128u * (255u - a)) / 255u);
            fwrite(px, 1, 3, f);
        }
        if (pad) {
            static const uint8_t zero[3] = {0, 0, 0};
            fwrite(zero, 1, pad, f);
        }
    }
    fclose(f);
    fprintf(stderr, "  [TEXDUMP] %s (%ux%u fmt 0x%02X)\n",
            path, w, h, s_gpu.texs[0].color);
    fflush(stderr);
}

/* The surface, resolved once per batch.
 *
 * dma_resolve consults the contiguous arena's high-water mark and
 * surface_hits_image walks the image range; both were being done per pixel
 * -- dma_resolve twice -- which cost more than the rasterisation they
 * guarded. Neither answer can change inside a batch, because the colour
 * offset arrives as a method and a method cannot arrive mid-triangle.
 *
 * This is not a micro-optimisation for its own sake: the loader's video
 * paces on frames actually presented, so the rasteriser's throughput is the
 * playback rate. */
static uint8_t *s_surface;          /* host address of surface row 0 */

/* Element index of pixel (x, y) in the current colour surface, relative to
 * the `row` it sets: the row itself, or the surface base for a swizzled one. */
static inline size_t surface_index(int x, int y, uint8_t **row)
{
    if (s_swz_on) {
        *row = s_surface;
        return swizzle_deposit((uint32_t)x, s_swz_mx)
             | swizzle_deposit((uint32_t)y, s_swz_my);
    }
    *row = s_surface + (size_t)y * s_gpu.pitch;
    return (size_t)x;
}

static int surface_begin_batch(const uint8_t *mem)
{
    uint32_t base = dma_resolve(s_gpu.color_offset);

    surface_swizzle_update();

    if (surface_hits_image(base, (s_gpu.clip_y + s_gpu.clip_h) * s_gpu.pitch))
        return 0;
    s_surface = (uint8_t *)mem + base;
    return 1;
}

static uint32_t pack_color(const float c[4]);

/* One GL blend factor, per channel (r g b a). */
static void blend_factor(uint32_t f, const float s[4], const float d[4],
                         float out[4])
{
    int k;
    for (k = 0; k < 4; k++) {
        float c = (float)((s_gpu.blend_color >> (k == 3 ? 24 : 16 - 8 * k))
                          & 0xFF) / 255.0f;
        switch (f) {
        case 0x0000: out[k] = 0.0f;            break;   /* ZERO                */
        case 0x0001: out[k] = 1.0f;            break;   /* ONE                 */
        case 0x0300: out[k] = s[k];            break;   /* SRC_COLOR           */
        case 0x0301: out[k] = 1.0f - s[k];     break;
        case 0x0302: out[k] = s[3];            break;   /* SRC_ALPHA           */
        case 0x0303: out[k] = 1.0f - s[3];     break;
        case 0x0304: out[k] = d[3];            break;   /* DST_ALPHA           */
        case 0x0305: out[k] = 1.0f - d[3];     break;
        case 0x0306: out[k] = d[k];            break;   /* DST_COLOR           */
        case 0x0307: out[k] = 1.0f - d[k];     break;
        case 0x0308: out[k] = k == 3 ? 1.0f : fminf(s[3], 1.0f - d[3]); break;
        case 0x8001: out[k] = c;               break;   /* CONSTANT_COLOR      */
        case 0x8002: out[k] = 1.0f - c;        break;
        case 0x8003: out[k] = (float)(s_gpu.blend_color >> 24) / 255.0f; break;
        case 0x8004: out[k] = 1.0f - (float)(s_gpu.blend_color >> 24) / 255.0f; break;
        default:     out[k] = f ? 1.0f : 0.0f; break;
        }
    }
}

static void put_pixel(uint8_t *mem, uint32_t bpp, int x, int y, uint32_t argb)
{
    uint8_t *row;
    size_t xi;

    (void)mem;
    if (x < (int)s_gpu.clip_x || x >= (int)(s_gpu.clip_x + s_gpu.clip_w))
        return;
    if (y < (int)s_gpu.clip_y || y >= (int)(s_gpu.clip_y + s_gpu.clip_h))
        return;
    /* A swizzled target is 1<<log on a side, whatever the clip says: past
     * it the swizzle index wraps onto other texels (xemu bounds it too). */
    if (s_swz_on && ((uint32_t)x >> ((s_gpu.format >> 16) & 0xF)
                     || (uint32_t)y >> ((s_gpu.format >> 24) & 0xF)))
        return;
    s_gpu.pixels++;
    if ((argb & 0x00FFFFFFu) > (s_gpu.pixel_max & 0x00FFFFFFu))
        s_gpu.pixel_max = argb;
    xi = surface_index(x, y, &row);

    /* Blending, with the GL factor set and equations the NV2A takes.
     *
     * Only SRC_ALPHA / ONE_MINUS_SRC_ALPHA used to be honoured and every other
     * pair was written opaque. Menus never noticed; a race does: Burnout 3
     * finishes its 3D frame with screen-space passes that modulate or add
     * over the scene, and written opaque they paint the whole view over. */
    if (s_gpu.blend_enable
        && !(s_gpu.blend_sfactor == 1 && s_gpu.blend_dfactor == 0)) {
        uint32_t dst = 0xFF000000u;
        float sc[4], dc[4], sf[4], df[4], out[4];
        int k;
        if (bpp == 4) {
            dst = ((const uint32_t *)row)[xi];
        } else if (bpp == 2) {
            uint32_t t = ((const uint16_t *)row)[xi];
            dst = 0xFF000000u | ((t & 0xF800u) << 8) | ((t & 0x07E0u) << 5)
                | ((t & 0x001Fu) << 3);
        }
        for (k = 0; k < 4; k++) {           /* r g b a, 0..1 */
            int sh = k == 3 ? 24 : 16 - 8 * k;
            sc[k] = (float)((argb >> sh) & 0xFF) / 255.0f;
            dc[k] = (float)((dst  >> sh) & 0xFF) / 255.0f;
        }
        blend_factor(s_gpu.blend_sfactor, sc, dc, sf);
        blend_factor(s_gpu.blend_dfactor, sc, dc, df);
        for (k = 0; k < 4; k++) {
            float a = sc[k] * sf[k], b = dc[k] * df[k];
            switch (s_gpu.blend_equation) {
            case 0x800A: out[k] = a - b; break;               /* SUBTRACT     */
            case 0x800B: out[k] = b - a; break;               /* REV_SUBTRACT */
            case 0x8007: out[k] = fminf(sc[k], dc[k]); break; /* MIN          */
            case 0x8008: out[k] = fmaxf(sc[k], dc[k]); break; /* MAX          */
            default:     out[k] = a + b; break;               /* ADD          */
            }
        }
        argb = pack_color(out);
    }

    if (s_gpu.color_mask != 0x01010101u) {
        uint32_t keep = 0, old;
        if (!(s_gpu.color_mask & 0x01000000u)) keep |= 0xFF000000u;
        if (!(s_gpu.color_mask & 0x00010000u)) keep |= 0x00FF0000u;
        if (!(s_gpu.color_mask & 0x00000100u)) keep |= 0x0000FF00u;
        if (!(s_gpu.color_mask & 0x00000001u)) keep |= 0x000000FFu;
        if (keep == 0xFFFFFFFFu)
            return;
        if (bpp == 4) {
            old = ((const uint32_t *)row)[xi];
        } else {
            uint32_t t = ((const uint16_t *)row)[xi];
            old = ((t & 0xF800u) << 8) | ((t & 0x07E0u) << 5) | ((t & 0x001Fu) << 3);
        }
        argb = (argb & ~keep) | (old & keep);
    }
    if (bpp == 4) {
        ((uint32_t *)row)[xi] = argb;
    } else if (bpp == 2) {
        ((uint16_t *)row)[xi] = (uint16_t)(((argb >> 8) & 0xF800)
                                        | ((argb >> 5) & 0x07E0)
                                        | ((argb >> 3) & 0x001F));
    }
}

/* Half-space fill. Barycentric edge functions rather than scanline slopes:
 * the same test decides both windings, so a title that emits clockwise
 * triangles does not silently render nothing. */
static void raster_triangle(const float a[2], const float b[2],
                            const float c[2], uint32_t argb,
                            const float uv[3][2])
{
    uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset();
    uint32_t bpp = surface_bpp();
    float area;
    int minx, maxx, miny, maxy, x, y;
    int textured = uv && s_gpu.texs[0].valid;

    if (bpp != 4 && bpp != 2)
        return;

    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (area == 0.0f)
        return;                            /* degenerate */

    /* Where this batch writes. The same check the per-pixel path made, made
     * once: a surface address landing on the title's own image is no safer
     * one pixel at a time than 4.9 MB at once. */
    if (!surface_begin_batch(mem))
        return;

    minx = (int)floorf(fminf(a[0], fminf(b[0], c[0])));
    maxx = (int)ceilf (fmaxf(a[0], fmaxf(b[0], c[0])));
    miny = (int)floorf(fminf(a[1], fminf(b[1], c[1])));
    maxy = (int)ceilf (fmaxf(a[1], fmaxf(b[1], c[1])));

    if (minx < (int)s_gpu.clip_x) minx = (int)s_gpu.clip_x;
    if (miny < (int)s_gpu.clip_y) miny = (int)s_gpu.clip_y;
    if (maxx > (int)(s_gpu.clip_x + s_gpu.clip_w)) maxx = (int)(s_gpu.clip_x + s_gpu.clip_w);
    if (maxy > (int)(s_gpu.clip_y + s_gpu.clip_h)) maxy = (int)(s_gpu.clip_y + s_gpu.clip_h);
    if (minx >= maxx || miny >= maxy) {
        s_gpu.tris_skipped_offscreen++;
        return;
    }

    for (y = miny; y < maxy; y++) {
        for (x = minx; x < maxx; x++) {
            float px = (float)x + 0.5f, py = (float)y + 0.5f;
            float w0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
            float w1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0]);
            float w2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0]);
            if (!((w0 >= 0 && w1 >= 0 && w2 >= 0)
               || (w0 <= 0 && w1 <= 0 && w2 <= 0)))
                continue;
            if (textured) {
                /* Barycentric, straight from the edge functions already
                 * computed: w1 is the area opposite a, w2 opposite b, w0
                 * opposite c, and the three sum to the whole triangle.
                 *
                 * No perspective divide. These are screen-space vertices with
                 * no w to divide by -- which is exactly the case a full-screen
                 * pass is, and the only case that reaches here. */
                uint32_t texel;
                float su = (w1 * uv[0][0] + w2 * uv[1][0] + w0 * uv[2][0]) / area;
                float sv = (w1 * uv[0][1] + w2 * uv[1][1] + w0 * uv[2][1]) / area;
                if (su < 0.0f) su = 0.0f;
                if (sv < 0.0f) sv = 0.0f;
                if (sample_texture((uint32_t)su, (uint32_t)sv, &texel)) {
                    put_pixel(mem, bpp, x, y, texel);
                    continue;
                }
            }
            put_pixel(mem, bpp, x, y, argb);
        }
    }
    s_gpu.tris_drawn++;
    note_drawn();
}

/* Attribute 3 is diffuse colour in every NV2A layout that sets one. Absent it,
 * white -- a visible wrong colour beats an invisible correct one during
 * bring-up. */
/* Which attribute carries the colour.
 *
 * Slot 3 is diffuse by convention and titles that follow it are read straight
 * from there. Half-Life 2 does not: its vertex is position, colour, texcoord
 * at stride 24, and the colour arrives in slot 5. So fall back to the format
 * rather than the slot number -- D3DCOLOR is the one attribute type that is
 * only ever a colour, which makes it a stronger signal than the convention. */
static const VertexAttr *color_attr(void)
{
    uint32_t a;

    if (s_gpu.attr[3].offset && s_gpu.attr[3].stride)
        return &s_gpu.attr[3];
    for (a = 0; a < NV_VERTEX_ATTRS; a++)
        if (s_gpu.attr[a].type == 0 && s_gpu.attr[a].size == 4
                && s_gpu.attr[a].offset && s_gpu.attr[a].stride)
            return &s_gpu.attr[a];
    return &s_gpu.attr[3];
}

/* Attribute 9 is texture coordinate 0 in the NV2A vertex layout, the same way
 * 0 is position and 3 is diffuse -- for a title that follows the convention.
 *
 * Half-Life 2 does not, in either place. Its menu and HUD vertex is position,
 * colour, texcoord at stride 24, with the colour in slot 5 and the texcoords
 * in slot 7, so reading slot 9 found nothing and every batch drew untextured.
 * That is invisible rather than wrong-looking: the menu paints a full-screen
 * quad and then draws its text over it, and with no sampling both come out
 * white, so the screen is blank white and nothing suggests the text was ever
 * drawn.
 *
 * Falling back to the format works because the three attributes of such a
 * vertex are distinguishable: position is float3, colour is D3DCOLOR, and a
 * float2 is a texture coordinate and nothing else.
 *
 * ponytail: takes the first float2 it finds, so a title with two texcoord sets
 * gets stage 0's -- which is what this single-texture rasteriser samples
 * anyway. Multi-texture wants the D3D11 translator, not another heuristic. */
static const VertexAttr *texcoord_attr(void)
{
    uint32_t a;

    if (s_gpu.attr[9].offset && s_gpu.attr[9].stride)
        return &s_gpu.attr[9];
    for (a = 0; a < NV_VERTEX_ATTRS; a++)
        if (s_gpu.attr[a].type == 2 && s_gpu.attr[a].size == 2
                && s_gpu.attr[a].offset && s_gpu.attr[a].stride)
            return &s_gpu.attr[a];
    return &s_gpu.attr[9];
}

/* Texel coordinates, whichever convention the title used.
 *
 * The two are not interchangeable and the format decides which is in force: a
 * swizzled texture is addressed in [0,1], a linear one in texels. Both are
 * scaled to texels here so that everything downstream -- the barycentric
 * interpolation and the sampler -- works in one unit.
 *
 * This mattered the moment swizzled formats became samplable. Normalised
 * coordinates truncated to a texel index land on texel 0 for any coordinate
 * below 1.0, so a whole quad sampled a single texel and came out flat: the
 * background painted one near-black colour, which looks like a texture that
 * decoded wrong rather than one that was never indexed. */
static int fetch_texcoord(uint32_t index, float out[2])
{
    float t[4];

    if (!fetch_attr(texcoord_attr(), index, t))
        return 0;
    out[0] = t[0];
    out[1] = t[1];
    if (tex_size_from_format(s_gpu.texs[0].color)) {
        out[0] *= (float)s_gpu.texs[0].width;
        out[1] *= (float)s_gpu.texs[0].height;
    }
    return 1;
}

static uint32_t vertex_color(uint32_t index)
{
    float c[4];

    if (!fetch_attr(color_attr(), index, c))
        return 0xFFFFFFFFu;
    return ((uint32_t)(c[3] * 255.0f) << 24)
         | ((uint32_t)(c[0] * 255.0f) << 16)
         | ((uint32_t)(c[1] * 255.0f) <<  8)
         |  (uint32_t)(c[2] * 255.0f);
}

/* ---- Fixed-function transform and lighting --------------------------------
 *
 * With TRANSFORM_EXECUTION_MODE on "fixed" (not "program") and a composite
 * matrix uploaded, attribute 0 is an object-space position and the hardware
 * computes
 *     clip[i] = sum_j M[4i+j] * pos[j]
 * with the 16 floats in the order the methods deliver them (translation in
 * M[3], M[7], M[11]; X-Men Legends' menu matrix ends in the row 0 0 0 1), then
 *     screen = clip.xyz / clip.w + viewport offset (c[59]).
 * The composite matrix carries the viewport scale for the *logical* surface;
 * with anti-aliasing the result is scaled up to the real surface.
 *
 * The result is handed on in the same shape a vertex program produces
 * (Nv2aVshOutput, position already in screen space, w the clip w), so a
 * fixed-function batch shares the program path's near-plane clipping,
 * texturing, combiners and depth buffer.
 *
 * ponytail: no texture-coordinate generation or texture matrices (texture
 * coordinates are taken from the attribute streams as they are), no fog
 * coordinate, no specular, no point sprites. */

/* Is this batch transformed by the fixed-function unit? The transform state
 * says, however the vertices arrived. Inline-array batches used to be sent to
 * the screen-space path regardless -- and Virtua Cop 3 draws every speaker's
 * face, hair, teeth and lashes in the comm window inline (the facial
 * animation morphs them on the CPU and hands them over with DrawPrimitiveUP),
 * in object space under the fixed-function unit: taken as screen pixels, each
 * face collapsed into a speck in the corner and the speakers were drawn as a
 * headset around nothing. RECOMP_INLINE_FFP=0: the old rule. */
static int batch_is_ffp(void)
{
    static int inline_ffp = -1;
    if (inline_ffp < 0) {
        const char *e = getenv("RECOMP_INLINE_FFP");
        inline_ffp = !(e && e[0] == '0');
    }
    return s_gpu.composite_set && (s_gpu.xf_mode & 3) != 2
        && (inline_ffp || !s_gpu.inline_active);
}

/* Fixed-function vertex lighting (SET_LIGHTING_ENABLE).
 *
 * With lighting on, the diffuse colour the combiners see is computed per
 * vertex from the normal and up to eight lights; the vertex's own colour
 * stream is ignored unless SET_COLOR_MATERIAL routes it in. Using the colour
 * stream anyway is what drew every lit mesh -- characters, streets -- black.
 *
 * XDK D3D pre-multiplies material into the light colours and folds
 * emission + material ambient * global ambient into SCENE_AMBIENT_COLOR, so
 * the hardware sum is simply
 *   colour = scene_ambient + sum_i atten_i * (ambient_i + diffuse_i * max(0, N.L_i))
 * with alpha from SET_MATERIAL_ALPHA. Everything is in eye space.
 *
 * ponytail: normals go through the model-view matrix itself rather than the
 * inverse transpose (exact for rotations and uniform scale), no specular, no
 * spot cones, no back-face colours, no skinning. Add them when a mesh looks
 * wrong rather than dark. */
#define NV_LIGHTS 8

/* RECOMP_FFP_FLIP_NORMALS: a compatibility option, off by default. See
 * lit_color(). */
static int ffp_flip_normals(void)
{
    static int on = -1;

    if (on < 0)
        on = getenv("RECOMP_FFP_FLIP_NORMALS") != NULL;
    return on;
}

static int lit_color(uint32_t index, float out[4])
{
    const float *mv = (const float *)&s_reg[0x0480 / 4];
    float pos[4], nrm[4], vc[4], e[3], n[3], len;
    uint32_t mask = s_reg[0x03BC / 4], colmat = s_reg[0x0298 / 4];
    int i, have_vc;

    if (!s_reg[0x0314 / 4] || !s_gpu.attr[2].size)
        return 0;
    if (!fetch_attr(&s_gpu.attr[0], index, pos)
     || !fetch_attr(&s_gpu.attr[2], index, nrm))
        return 0;
    have_vc = fetch_attr(color_attr(), index, vc);

    for (i = 0; i < 3; i++) {
        e[i] = mv[4 * i] * pos[0] + mv[4 * i + 1] * pos[1]
             + mv[4 * i + 2] * pos[2] + mv[4 * i + 3];
        n[i] = mv[4 * i] * nrm[0] + mv[4 * i + 1] * nrm[1]
             + mv[4 * i + 2] * nrm[2];
    }
    len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len > 1e-8f) { n[0] /= len; n[1] /= len; n[2] /= len; }
    /* Optional (RECOMP_FFP_FLIP_NORMALS): light the side the viewer sees.
     * Some meshes carry normals that face away from the camera (X-Men
     * Legends' streets and sidewalks: authentic file data, drawn with culling
     * off), and lighting them as stored leaves only the light's ambient term
     * -- black ground. Flipping a normal that points away from the eye is
     * two-sided lighting with the back material equal to the front one.
     * This is NOT hardware behaviour: it applies even when the title left
     * two-sided lighting off (NV097_SET_TWO_SIDE_LIGHT_EN, method 0x17C4,
     * which X-Men Legends writes as 0), and how the hardware makes such a mesh
     * look right is not established. So it is a compatibility option a game
     * project turns on for meshes it has seen need it, and off otherwise, so
     * it cannot change how any other title is lit.
     * ponytail: per vertex, not per face; exact for flat ground, a vertex on
     * a silhouette may pick the other side. */
    if (ffp_flip_normals() && n[0] * e[0] + n[1] * e[1] + n[2] * e[2] > 0.0f) {
        n[0] = -n[0]; n[1] = -n[1]; n[2] = -n[2];
    }

    out[0] = reg_f(0x0A10); out[1] = reg_f(0x0A14); out[2] = reg_f(0x0A18);
    for (i = 0; i < NV_LIGHTS; i++) {
        uint32_t kind = (mask >> (2 * i)) & 3, b = 0x1000 + (uint32_t)i * 0x80;
        float l[3], att = 1.0f, ndl, amb[3], dif[3];
        int k;

        if (!kind)
            continue;
        if (kind == 1) {                                    /* infinite */
            l[0] = reg_f(b + 0x34); l[1] = reg_f(b + 0x38); l[2] = reg_f(b + 0x3C);
        } else {                                            /* local / spot */
            float d;
            l[0] = reg_f(b + 0x5C) - e[0];
            l[1] = reg_f(b + 0x60) - e[1];
            l[2] = reg_f(b + 0x64) - e[2];
            d = sqrtf(l[0] * l[0] + l[1] * l[1] + l[2] * l[2]);
            if (d > reg_f(b + 0x24) && reg_f(b + 0x24) > 0.0f)
                continue;                                   /* out of range */
            if (d > 1e-8f) { l[0] /= d; l[1] /= d; l[2] /= d; }
            att = reg_f(b + 0x68) + reg_f(b + 0x6C) * d + reg_f(b + 0x70) * d * d;
            att = att > 1e-8f ? 1.0f / att : 1.0f;
        }
        ndl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
        if (ndl < 0.0f) ndl = 0.0f;
        for (k = 0; k < 3; k++) {
            amb[k] = reg_f(b + 0x00 + 4 * k);
            dif[k] = reg_f(b + 0x0C + 4 * k);
            /* COLOR_MATERIAL: 1 in the ambient (bits 2-3) or diffuse (bits
             * 4-5) field takes that material colour from the vertex. */
            if (have_vc && ((colmat >> 2) & 3) == 1) amb[k] *= vc[k];
            if (have_vc && ((colmat >> 4) & 3) == 1) dif[k] *= vc[k];
            out[k] += att * (amb[k] + dif[k] * ndl);
        }
    }
    out[3] = (have_vc && ((colmat >> 4) & 3) == 1) ? vc[3] : reg_f(0x03B4);
    for (i = 0; i < 4; i++)
        out[i] = out[i] < 0.0f ? 0.0f : out[i] > 1.0f ? 1.0f : out[i];
    return 1;
}

/* Vertex blending (SET_SKIN_MODE, 0x0328), as xemu's fixed-function shader
 * does it: the position is a weighted sum of the object position through up
 * to four model-view matrices (0x0480 + 0x40 k), then the projection matrix
 * (0x0440), which like the composite carries the viewport scale. Modes 1, 3
 * and 5 derive the last weight as one minus the others. The composite matrix
 * is meaningless for these batches -- D3D leaves whatever it last held -- so
 * skinned meshes (characters, and much of Virtua Cop 3's set) landed at
 * stale positions, mostly off screen. RECOMP_FFP_SKIN=0 turns this off.
 * Returns 0 when skinning is off (the caller uses the composite). */
static int ffp_skinned_clip(uint32_t index, const float in[4], float clip[4])
{
    static int off = -1;
    static uint32_t logged;
    uint32_t mode = s_reg[0x0328 / 4];
    float wt[4] = {0.0f, 0.0f, 0.0f, 1.0f}, ww[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float eye[4] = {0.0f, 0.0f, 0.0f, 0.0f}, proj[16];
    const float *p = (const float *)&s_reg[0x0440 / 4];
    int nm, k, i, j;

    static int composite = -1;

    if (off < 0) {
        const char *e = getenv("RECOMP_FFP_SKIN");
        off = e && e[0] == '0';
    }
    /* Unskinned batches keep the composite matrix unless RECOMP_FFP_MVP=1
     * asks for model-view 0 * projection (xemu's form) -- which drew nothing
     * of Virtua Cop 3. */
    if (composite < 0)
        composite = getenv("RECOMP_FFP_MVP") == NULL;
    if (mode > 6 || off || (!mode && composite))
        return 0;
    if (!(logged & (1u << mode))) {
        logged |= 1u << mode;
        fprintf(stderr, "  [GPU] fixed-function skinning, mode %u\n", mode);
    }
    if (mode)
        fetch_attr(&s_gpu.attr[1], index, wt);          /* WEIGHT */
    switch (mode) {
    case 0:  nm = 1; ww[0] = 1.0f; break;          /* no blending: model-view 0 */
    case 1:  nm = 2; ww[0] = wt[0]; ww[1] = 1.0f - wt[0]; break;
    case 2:  nm = 2; ww[0] = wt[0]; ww[1] = wt[1]; break;
    case 3:  nm = 3; ww[0] = wt[0]; ww[1] = wt[1]; ww[2] = 1.0f - wt[0] - wt[1]; break;
    case 4:  nm = 3; ww[0] = wt[0]; ww[1] = wt[1]; ww[2] = wt[2]; break;
    case 5:  nm = 4; ww[0] = wt[0]; ww[1] = wt[1]; ww[2] = wt[2];
             ww[3] = 1.0f - wt[0] - wt[1] - wt[2]; break;
    default: nm = 4; ww[0] = wt[0]; ww[1] = wt[1]; ww[2] = wt[2]; ww[3] = wt[3]; break;
    }
    for (k = 0; k < nm; k++) {
        const float *mv = (const float *)&s_reg[(0x0480 + 0x40 * k) / 4];
        for (i = 0; i < 4; i++)
            eye[i] += ww[k] * (mv[4 * i] * in[0] + mv[4 * i + 1] * in[1]
                             + mv[4 * i + 2] * in[2] + mv[4 * i + 3] * in[3]);
    }
    /* Project. Virtua Cop 3 never sets the projection methods: D3D leaves the
     * projection (with the viewport) in the composite, transform constants
     * 0-3, and the bone matrices carry the whole model-view. Projecting with
     * the empty 0x0440 matrix gave every skinned vertex w = 0, and the
     * triangles were thrown away -- the hips, thighs and arms of nearly every
     * person in the game. */
    for (i = 0; i < 16 && p[i] == 0.0f; i++)
        ;
    if (i == 16) {
        for (i = 0; i < 4; i++)
            memcpy(&proj[4 * i], nv2a_vsh_constant((uint32_t)i), 16);
        p = proj;
    }
    for (i = 0; i < 4; i++) {
        clip[i] = 0.0f;
        for (j = 0; j < 4; j++)
            clip[i] += p[4 * i + j] * eye[j];
    }
    return 1;
}

/* Eye-space position and unit normal of a fixed-function vertex, blended
 * through the skinning matrices like the position is (model-view 0 when
 * skinning is off). Normals go through the matrices themselves, as
 * lit_color does. Returns 0 without a normal. */
static int ffp_eye(uint32_t index, float e[3], float n[3])
{
    uint32_t mode = s_reg[0x0328 / 4];
    float pos[4], nrm[4], wt[4] = {0.0f, 0.0f, 0.0f, 1.0f}, ww[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float len;
    int nm = 1, k, i;

    if (!s_gpu.attr[2].size || !fetch_attr(&s_gpu.attr[0], index, pos)
        || !fetch_attr(&s_gpu.attr[2], index, nrm))
        return 0;
    if (mode && mode <= 6) {
        fetch_attr(&s_gpu.attr[1], index, wt);
        nm = mode <= 2 ? 2 : mode <= 4 ? 3 : 4;
        for (k = 0; k < 4; k++)
            ww[k] = k < nm ? wt[k] : 0.0f;
        if (mode & 1) {                        /* last weight implied */
            ww[nm - 1] = 1.0f;
            for (k = 0; k < nm - 1; k++)
                ww[nm - 1] -= wt[k];
        }
    }
    for (i = 0; i < 3; i++)
        e[i] = n[i] = 0.0f;
    for (k = 0; k < nm; k++) {
        const float *mv = (const float *)&s_reg[(0x0480 + 0x40 * k) / 4];
        for (i = 0; i < 3; i++) {
            e[i] += ww[k] * (mv[4 * i] * pos[0] + mv[4 * i + 1] * pos[1]
                           + mv[4 * i + 2] * pos[2] + mv[4 * i + 3] * pos[3]);
            n[i] += ww[k] * (mv[4 * i] * nrm[0] + mv[4 * i + 1] * nrm[1]
                           + mv[4 * i + 2] * nrm[2]);
        }
    }
    len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len > 1e-8f)
        for (i = 0; i < 3; i++)
            n[i] /= len;
    return 1;
}

/* Fixed-function texture coordinate generation (SET_TEXGEN_S/T/R/Q,
 * 0x03C0 + 0x10 * stage + 4 * component): normal map, reflection map and
 * sphere map, from the eye-space normal and view vector. Eye- and
 * object-linear (which need their planes) keep the vertex's coordinate.
 * Virtua Cop 3 lights its people this way; without it every vertex looked
 * up one texel and faces came out a flat colour. */
static void ffp_texgen(uint32_t index, int st, float tc[4])
{
    float e[3], n[3], u[3], r[3], d, len;
    uint32_t mode[4];
    int c, any = 0;

    for (c = 0; c < 4; c++) {
        mode[c] = s_reg[(0x03C0 + 0x10 * st + 4 * c) / 4];
        if (mode[c] == 0x8511 || mode[c] == 0x8512 || mode[c] == 0x2402)
            any = 1;
    }
    if (!any || !ffp_eye(index, e, n))
        return;
    len = sqrtf(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    for (c = 0; c < 3; c++)
        u[c] = len > 1e-8f ? e[c] / len : 0.0f;
    d = n[0] * u[0] + n[1] * u[1] + n[2] * u[2];
    for (c = 0; c < 3; c++)
        r[c] = u[c] - 2.0f * d * n[c];
    for (c = 0; c < 4; c++) {
        switch (mode[c]) {
        case 0x8511:                                       /* NORMAL_MAP */
            if (c < 3) tc[c] = n[c];
            break;
        case 0x8512:                                       /* REFLECTION_MAP */
            if (c < 3) tc[c] = r[c];
            break;
        case 0x2402: {                                     /* SPHERE_MAP */
            float m = 2.0f * sqrtf(r[0] * r[0] + r[1] * r[1] + (r[2] + 1.0f) * (r[2] + 1.0f));
            if (c < 2 && m > 1e-8f) tc[c] = r[c] / m + 0.5f;
            break;
        }
        default:
            break;
        }
    }
    if (!mode[3])
        tc[3] = 1.0f;
}

/* One fixed-function vertex, in the shape a vertex program produces. */
static int ffp_vertex(uint32_t index, Nv2aVshOutput *out)
{
    const float *off = nv2a_vsh_constant(59);
    float in[4], clip[4], c[4], w, cm[16];
    const float *m = cm;
    uint32_t st;
    int i;
    static int methods_only = -1;

    /* The composite as the hardware holds it: constant slots 0-3, which the
     * composite methods and CONSTANT_LOAD uploads both write. Reading only
     * the methods' copy left objects whose matrix arrived as constants at a
     * stale transform -- Virtua Cop 3's rooms, flung off screen in combat.
     * RECOMP_FFP_CMAT_METHODS=1 reads the methods' copy as before. */
    if (methods_only < 0)
        methods_only = getenv("RECOMP_FFP_CMAT_METHODS") != NULL;
    if (methods_only)
        m = s_gpu.composite;
    else
        for (i = 0; i < 4; i++)
            memcpy(&cm[4 * i], nv2a_vsh_constant((uint32_t)i), 16);

    if (!fetch_attr(&s_gpu.attr[0], index, in))
        return 0;
    if (!ffp_skinned_clip(index, in, clip))
        for (i = 0; i < 4; i++)
            clip[i] = m[4 * i] * in[0] + m[4 * i + 1] * in[1]
                    + m[4 * i + 2] * in[2] + m[4 * i + 3] * in[3];
    {
        /* RECOMP_FFP_TRACE=<flag file>: while it exists, the matrices behind
         * the first vertex of up to 8 fixed-function batches. */
        static const char *flag = (const char *)-1;
        static int n;
        static uint32_t last_draw;
        if (flag == (const char *)-1)
            flag = getenv("RECOMP_FFP_TRACE");
        if (flag && n < 8 && s_gpu.draws != last_draw) {
            FILE *fl = fopen(flag, "rb");
            if (fl) {
                const float *mv = (const float *)&s_reg[0x0480 / 4];
                const float *pj = (const float *)&s_reg[0x0440 / 4];
                const float *c58 = nv2a_vsh_constant(58);
                int r;
                fclose(fl);
                last_draw = s_gpu.draws;
                n++;
                fprintf(stderr, "[FFP] skin %u in %g %g %g %g clip %g %g %g %g "
                        "c58 %g %g %g %g c59 %g %g %g %g\n", s_reg[0x0328 / 4],
                        in[0], in[1], in[2], in[3], clip[0], clip[1], clip[2], clip[3],
                        c58[0], c58[1], c58[2], c58[3], off[0], off[1], off[2], off[3]);
                for (r = 0; r < 4; r++)
                    fprintf(stderr, "[FFP]   comp %9.4g %9.4g %9.4g %9.4g | mv %9.4g %9.4g %9.4g %9.4g"
                            " | proj %9.4g %9.4g %9.4g %9.4g\n",
                            m[4 * r], m[4 * r + 1], m[4 * r + 2], m[4 * r + 3],
                            mv[4 * r], mv[4 * r + 1], mv[4 * r + 2], mv[4 * r + 3],
                            pj[4 * r], pj[4 * r + 1], pj[4 * r + 2], pj[4 * r + 3]);
            }
        }
    }
    /* A vertex behind the camera (w < 0) is kept: the clipper cuts it at the
     * near plane, and rejecting it dropped every batch that reached behind
     * the eye -- X-Men Legends' street and sidewalk meshes, which extend past
     * a top-down camera. Only w = 0 has no image. */
    w = clip[3];
    if (fabsf(w) <= 1e-6f)
        return 0;

    memset(out, 0, sizeof *out);
    out->pos[0] = (clip[0] / w + off[0]) * s_gpu.aa_sx;
    out->pos[1] = (clip[1] / w + off[1]) * s_gpu.aa_sy;
    out->pos[2] = clip[2] / w + off[2];
    out->pos[3] = w;

    if (!lit_color(index, c) && !fetch_attr(color_attr(), index, c))
        c[0] = c[1] = c[2] = c[3] = 1.0f;
    for (i = 0; i < 4; i++)
        out->d0[i] = c[i] < 0.0f ? 0.0f : c[i] > 1.0f ? 1.0f : c[i];

    fetch_attr(texcoord_attr(), index, out->tex[0]);
    for (st = 1; st < 4; st++)
        fetch_attr(&s_gpu.attr[9 + st], index, out->tex[st]);
    /* Texture matrices (SET_TEXTURE_MATRIX_ENABLE 0x0420 + 4i, matrix
     * 0x06C0 + 0x40i), laid out like the other fixed-function matrices.
     * Without them a coordinate the title steers through a matrix sampled
     * the wrong place -- or one place: VC3's faces came out a flat colour. */
    for (st = 0; st < 4; st++) {
        static uint32_t seen;
        uint32_t gen = s_reg[(0x03C0 + 0x10 * st) / 4] | s_reg[(0x03C4 + 0x10 * st) / 4];
        if ((s_reg[(0x0420 + 4 * st) / 4] || gen) && !(seen & (1u << st))) {
            seen |= 1u << st;
            fprintf(stderr, "  [GPU] fixed-function stage %d: texture matrix %u, texgen S %X T %X\n",
                    st, s_reg[(0x0420 + 4 * st) / 4], s_reg[(0x03C0 + 0x10 * st) / 4],
                    s_reg[(0x03C4 + 0x10 * st) / 4]);
        }
        ffp_texgen(index, st, out->tex[st]);
        if (s_reg[(0x0420 + 4 * st) / 4]) {
            const float *tm = (const float *)&s_reg[(0x06C0 + 0x40 * st) / 4];
            float t[4];
            for (i = 0; i < 4; i++)
                t[i] = tm[4 * i] * out->tex[st][0] + tm[4 * i + 1] * out->tex[st][1]
                     + tm[4 * i + 2] * out->tex[st][2] + tm[4 * i + 3] * out->tex[st][3];
            memcpy(out->tex[st], t, sizeof t);
        }
    }
    return 1;
}

/* An untransformed batch drawn as if it were screen space smears a few pixels
 * into the corner, so the batch has to be classified before it is rasterised.
 *
 * This used to demand that every vertex land inside the surface, which is a
 * different question and the wrong one: geometry that extends past the
 * viewport is ordinary, and clipping it is raster_triangle's job (it clamps
 * its span to the clip rect). The dashboard is exactly the case that exposed
 * it -- a full-screen pass drawn as one oversized triangle, vertices at
 * (-0.5,-0.5), (2*w,-0.5), (-0.5,2*h), all correct and all rejected.
 *
 * What actually separates the two is scale. Object-space positions are model
 * units, a handful either side of the origin; screen-space ones are measured
 * in pixels of a surface hundreds of pixels wide. So: the batch has to be able
 * to touch the surface at all, and it has to be bigger than object space.
 *
 * ponytail: a genuinely tiny screen-space sprite reads as object space and is
 * skipped. It is counted as skipped rather than silently dropped, and the
 * unambiguous answer needs the vertex-program state, which is not tracked yet.
 */
#define OBJECT_SPACE_SPAN 8.0f

/* The surface's anti-aliasing scale, never below 1, for positions that arrive
 * in logical pixels (pre-transformed vertices) and must land in real ones. */
static float aa_scale_x(void) { return s_gpu.aa_sx > 1.0f ? s_gpu.aa_sx : 1.0f; }
static float aa_scale_y(void) { return s_gpu.aa_sy > 1.0f ? s_gpu.aa_sy : 1.0f; }

static int batch_is_screen_space(void)
{
    float p[4], lo_x, hi_x, lo_y, hi_y;
    uint32_t i;

    if (!s_gpu.clip_w || !s_gpu.clip_h || !s_gpu.idx_count)
        return 0;
    if (!fetch_attr(&s_gpu.attr[0], s_gpu.idx[0], p))
        return 0;
    lo_x = hi_x = p[0];
    lo_y = hi_y = p[1];
    for (i = 1; i < s_gpu.idx_count; i++) {
        if (!fetch_attr(&s_gpu.attr[0], s_gpu.idx[i], p))
            return 0;
        if (p[0] < lo_x) lo_x = p[0];
        if (p[0] > hi_x) hi_x = p[0];
        if (p[1] < lo_y) lo_y = p[1];
        if (p[1] > hi_y) hi_y = p[1];
    }

    /* Entirely off the surface: nothing to draw under either reading. The
     * positions are in logical pixels and the clip rect is in real ones. */
    if (hi_x * aa_scale_x() < (float)s_gpu.clip_x
     || lo_x * aa_scale_x() > (float)(s_gpu.clip_x + s_gpu.clip_w)
     || hi_y * aa_scale_y() < (float)s_gpu.clip_y
     || lo_y * aa_scale_y() > (float)(s_gpu.clip_y + s_gpu.clip_h))
        return 0;

    /* Small enough to be model units rather than pixels. */
    if (hi_x - lo_x < OBJECT_SPACE_SPAN && hi_y - lo_y < OBJECT_SPACE_SPAN)
        return 0;

    return 1;
}

/* NV097 primitive types.
 *
 * These are the operand of SET_BEGIN_END, where 0 is END and the list starts
 * at 1. They were each one too low, so every title's geometry was decomposed
 * as the primitive below the one it asked for -- a strip as a fan, a fan as
 * quads, and TRIANGLES, the one case whose vertex count must be a multiple
 * of three, as a strip.
 *
 * The vertex order says which numbering is right without taking a table on
 * trust: a strip arrives in Z order and a fan in cyclic order, and they only
 * line up with the primitive under this one. */
#define NV_PRIM_POINTS         1
#define NV_PRIM_LINES          2
#define NV_PRIM_LINE_LOOP      3
#define NV_PRIM_LINE_STRIP     4
#define NV_PRIM_TRIANGLES      5
#define NV_PRIM_TRIANGLE_STRIP 6
#define NV_PRIM_TRIANGLE_FAN   7
#define NV_PRIM_QUADS          8
#define NV_PRIM_QUAD_STRIP     9
#define NV_PRIM_POLYGON        10

/* How many post-draw captures to keep: enough to see whether the geometry
 * is stable from frame to frame, few enough not to fill a directory. */
#define FB_DUMP_AFTER_DRAW 8
static int s_drawn_dumps;

static void dump_surface_bmp(void);

/* A fixed-function batch without texture coordinates is drawn untextured, as
 * the screen-space path does, whatever stale texture the stage still holds. */
static int s_xf_no_tex;

/* Triangles bound for a back end: collected for the whole batch, handed over
 * in one draw() call by backend_flush(). Whatever feeds them -- the program
 * and fixed-function paths here, or the screen-space path below -- the back
 * end only ever sees surface pixels. Past the cap the rest of the batch is
 * dropped. */
#define NV_BACKEND_MAX_VERTS (NV_MAX_INDICES * 3)
static Nv2aVertex *s_bverts;     /* about 5.5 MB: allocated by the first vertex */
static Nv2aVertexEx *s_bext;     /* parallel: what the combiners read */
static uint32_t   s_bcount;

static Nv2aVertex *backend_slot(void)
{
    if (!s_bverts
        && !(s_bverts = (Nv2aVertex *)calloc(NV_BACKEND_MAX_VERTS, sizeof *s_bverts)))
        return NULL;
    if (!s_bext
        && !(s_bext = (Nv2aVertexEx *)calloc(NV_BACKEND_MAX_VERTS, sizeof *s_bext)))
        return NULL;
    if (s_bcount + 3 > NV_BACKEND_MAX_VERTS)
        return NULL;
    return &s_bverts[s_bcount];
}

static float fog_factor(float d);

/* The combiner inputs of a program-path vertex, beside its Nv2aVertex. */
static void backend_ext_from_xf(const Nv2aVshOutput *v, Nv2aVertexEx *e)
{
    /* Once: this runs per vertex, and getenv walks the environment --
     * a third of the GPU thread in combat when it was looked up here. */
    static int fog_trace = -1;
    if (fog_trace < 0)
        fog_trace = getenv("RECOMP_FOG_TRACE") != NULL;
    e->specular = pack_color(v->d1);
    e->fog = fog_factor(v->fog[0]);
    memcpy(e->tex, v->tex, sizeof e->tex);
    if (fog_trace) {
        static unsigned lo, hi, on;
        if (e->fog < 0.5f) lo++; else hi++;
        if (s_gpu.fog_enable) on++;
        if ((lo + hi) % 200000 == 0)
            fprintf(stderr, "[FOG] vertices: %u factor<0.5, %u >=0.5, %u with fog on\n",
                    lo, hi, on);
    }
    if (s_gpu.fog_enable && e->fog < 0.5f && fog_trace) {
        static int n;
        if (n++ < 12)
            fprintf(stderr, "[FOG] mode %X params %g %g colour %08X | vertex fog %g %g %g %g"
                    " pos %g %g %g %g -> factor %g\n", s_gpu.fog_mode,
                    s_gpu.fog_param[0], s_gpu.fog_param[1], s_gpu.fog_color,
                    v->fog[0], v->fog[1], v->fog[2], v->fog[3],
                    v->pos[0], v->pos[1], v->pos[2], v->pos[3], e->fog);
    }
}

static void backend_from_xf(const Nv2aVshOutput *v, Nv2aVertex *o)
{
    float su = 1.0f, sv = 1.0f;

    if (tex_size_from_format(s_gpu.texs[0].color)) {
        su = (float)s_gpu.texs[0].width;
        sv = (float)s_gpu.texs[0].height;
    }
    o->x = v->pos[0];
    o->y = v->pos[1];
    o->z = v->pos[2];
    o->rhw = 1.0f / v->pos[3];
    o->diffuse = pack_color(v->d0);
    o->u = v->tex[0][0] * su;
    o->v = v->tex[0][1] * sv;
}

/* Whether program-path pixels go through the combiners: the same test the
 * software rasteriser makes for T.use_rc. */
static int backend_use_rc(void)
{
    static int no_rc = -1;
    if (no_rc < 0)
        no_rc = getenv("RECOMP_NO_COMBINERS") != NULL;
    return s_gpu.rc_seen && !no_rc;
}

static void backend_texture(int st, Nv2aTexture *tex)
{
    tex->offset = s_gpu.texs[st].offset;
    tex->width  = s_gpu.texs[st].width;
    tex->height = s_gpu.texs[st].height;
    tex->pitch  = s_gpu.texs[st].pitch;
    tex->color  = s_gpu.texs[st].color;
    tex->addr_u = s_gpu.texs[st].addr_u;
    tex->addr_v = s_gpu.texs[st].addr_v;
    /* A linear image has one level. The pitch says nothing about that:
     * CONTROL1's pitch is only meaningful for linear formats, and titles
     * leave a stale one set for the swizzled and compressed textures after
     * it -- which hid every mip chain VC3 has (its DXT textures all carry a
     * pitch) and gave a cube map a stale pitch the wrong face stride. */
    tex->levels = tex_size_from_format(s_gpu.texs[st].color) ? s_gpu.texs[st].levels : 1;
    tex->filter = s_gpu.texs[st].filter;
    tex->cube   = s_gpu.texs[st].cube;
    tex->palette = s_gpu.texs[st].color == 0x0B ? s_gpu.texs[st].palette : 0;
    tex->border  = s_gpu.texs[st].border;
    tex->border_color = s_gpu.texs[st].border_color;
}

/* `textured`: the batch carried texture coordinates, so the bound texture is
 * part of it. `use_rc`: the batch came through the program path, whose pixels
 * the software rasteriser shades with the register combiners (xf_rows), so
 * the back end gets their state and inputs too. */
/* What every batch handed to a back end carries besides its geometry: the
 * render state, stage-0 texture, visibility counter and combiner state. The
 * structures it points into are the caller's. */
static void backend_batch_init(Nv2aBatch *batch, Nv2aSurface *surf,
                               Nv2aRenderState *rs, Nv2aTexture *tex,
                               Nv2aTexture stex[4], int textured, int use_rc)
{
    int st;

    current_surface(surf);
    current_render_state(rs);
    memset(batch, 0, sizeof *batch);
    batch->texture = NULL;
    batch->state = rs;
    if (textured && s_gpu.texs[0].valid) {
        backend_texture(0, tex);
        batch->texture = tex;
    }
    if (s_gpu.zpass_enable)
        batch->zpass_out = &s_gpu.zpass_count;
    if (use_rc) {
        batch->rc = &s_gpu.rc;
        batch->fog_color = s_gpu.fog_color;
        for (st = 0; st < 4; st++) {
            if (!((s_gpu.rc.stage_program >> (st * 5)) & 0x1F) || !s_gpu.texs[st].valid)
                continue;
            backend_texture(st, &stex[st]);
            batch->stage[st] = &stex[st];
        }
    }
}

static void backend_flush(int textured, int use_rc)
{
    Nv2aSurface surf;
    Nv2aRenderState rs;
    Nv2aTexture tex, stex[4];
    Nv2aBatch batch;

    if (!s_bcount)
        return;
    backend_batch_init(&batch, &surf, &rs, &tex, stex, textured, use_rc);
    batch.vertices = s_bverts;
    batch.count = s_bcount;
    if (use_rc)
        batch.ext = s_bext;
    if (prof_on()) {
        uint64_t t0 = xbox_HostNowNs();
        s_backend->draw(&surf, &batch);
        s_prof.draw += xbox_HostNowNs() - t0;
        s_prof.draw_n++;
    } else {
        s_backend->draw(&surf, &batch);
    }
    s_gpu.tris_drawn += s_bcount / 3;
    s_bcount = 0;
    note_drawn();
}

/* One triangle by vertex index: gather position and, if the batch has one,
 * texture coordinate 0. A vertex whose position cannot be read is not drawn;
 * a batch whose texcoords cannot be read is drawn untextured rather than not
 * at all, so a missing coordinate stream costs the colour and not the shape.
 */
static void raster_indexed(uint32_t i0, uint32_t i1, uint32_t i2, uint32_t argb)
{
    float p[3][4], uv[3][2];
    int textured, j;

    if (!fetch_attr(&s_gpu.attr[0], i0, p[0])
     || !fetch_attr(&s_gpu.attr[0], i1, p[1])
     || !fetch_attr(&s_gpu.attr[0], i2, p[2]))
        return;
    for (j = 0; j < 3; j++) {                        /* logical -> real pixels */
        p[j][0] *= aa_scale_x();
        p[j][1] *= aa_scale_y();
    }

    textured = fetch_texcoord(i0, uv[0])
            && fetch_texcoord(i1, uv[1])
            && fetch_texcoord(i2, uv[2]);

    if (backend_draws()) {                 /* a back end rasterises */
        Nv2aVertex *o = backend_slot();
        const uint32_t ix[3] = { i0, i1, i2 };
        int k;

        if (!o)
            return;
        for (k = 0; k < 3; k++) {
            o[k].x = p[k][0];
            o[k].y = p[k][1];
            o[k].z = p[k][2];
            o[k].rhw = p[k][3];
            o[k].diffuse = vertex_color(ix[k]);
            o[k].u = textured ? uv[k][0] : 0.0f;
            o[k].v = textured ? uv[k][1] : 0.0f;
        }
        s_bcount += 3;
        return;
    }
    raster_triangle(p[0], p[1], p[2], argb,
                    textured ? (const float (*)[2])uv : NULL);
}

/* ---- 3D: vertex programs and depth -------------------------------------
 *
 * A batch drawn while TRANSFORM_EXECUTION_MODE says "program" carries
 * model-space positions. Each vertex is run through the title's own vertex
 * program (nv2a_vsh_interp.c), whose oPos output on Xbox D3D is already
 * screen space -- the runtime appends the viewport transform and the divide
 * by w -- with the clip-space w left in oPos.w. So the rasteriser gets pixel
 * coordinates and a depth, and w for perspective-correct texturing.
 *
 * ponytail: no clipping. A triangle with any vertex behind the eye (w <= 0)
 * is dropped rather than clipped, which loses the slivers that cross the near
 * plane; road right under the camera is where that shows. Clip in
 * homogeneous space if it matters. */

/* Depth buffers, host-side, one per zeta surface the title uses. The real one
 * lives in guest memory in a tiled format nothing here decodes, and nothing
 * the title does reads it back, so a float buffer per zeta offset is enough. */
#define NV_ZBUF_W 1280   /* 640x480 at 2x2 anti-aliasing */
#define NV_ZBUF_H 1024
static struct { uint32_t offset; float *z; } s_zbufs[4];
static int s_ftrace;            /* frame trace: 0 idle, 2 tracing, 3 done */
static int s_zbuf_next;

static float zclear_value(void)
{
    /* Zeta format in SURFACE_FORMAT bits 4-7: 1 is Z16, 2 is Z24S8. */
    uint32_t zf = (s_gpu.format >> 4) & 0xF;
    return zf == 1 ? (float)(s_gpu.zstencil_clear & 0xFFFF)
                   : (float)(s_gpu.zstencil_clear >> 8);
}

static float *zbuf_current(int create)
{
    int i;
    size_t k;

    for (i = 0; i < 4; i++)
        if (s_zbufs[i].z && s_zbufs[i].offset == s_gpu.zeta_offset)
            return s_zbufs[i].z;
    if (!create)
        return NULL;
    i = s_zbuf_next++ & 3;
    if (!s_zbufs[i].z)
        s_zbufs[i].z = (float *)malloc(sizeof(float) * NV_ZBUF_W * NV_ZBUF_H);
    if (!s_zbufs[i].z)
        return NULL;
    s_zbufs[i].offset = s_gpu.zeta_offset;
    for (k = 0; k < (size_t)NV_ZBUF_W * NV_ZBUF_H; k++)
        s_zbufs[i].z[k] = 3.4e38f;
    return s_zbufs[i].z;
}

static void zbuf_clear(void)
{
    float *z = zbuf_current(1), v = zclear_value();
    size_t k;
    if (z)
        for (k = 0; k < (size_t)NV_ZBUF_W * NV_ZBUF_H; k++)
            z[k] = v;
}

static int depth_pass(float z, float stored)
{
    switch (s_gpu.depth_func) {                   /* GL enums, as the NV2A */
    case 0x200: return 0;
    case 0x201: return z <  stored;
    case 0x202: return z == stored;
    case 0x203: return z <= stored;
    case 0x204: return z >  stored;
    case 0x205: return z != stored;
    case 0x206: return z >= stored;
    default:    return 1;
    }
}

static uint32_t pack_color(const float c[4])
{
    int i;
    uint32_t b[4];
    for (i = 0; i < 4; i++) {
        float f = c[i] < 0.0f ? 0.0f : (c[i] > 1.0f ? 1.0f : c[i]);
        b[i] = (uint32_t)(f * 255.0f + 0.5f);
    }
    return (b[3] << 24) | (b[0] << 16) | (b[1] << 8) | b[2];
}

static uint32_t modulate(uint32_t t, const float c[4])
{
    float f[4];
    f[0] = (float)((t >> 16) & 0xFF) / 255.0f * c[0];
    f[1] = (float)((t >> 8) & 0xFF) / 255.0f * c[1];
    f[2] = (float)(t & 0xFF) / 255.0f * c[2];
    f[3] = (float)(t >> 24) / 255.0f * c[3];
    return pack_color(f);
}

/* Bytes one texel of a (non-DXT) format takes, for cube-face strides. */
static uint32_t tex_texel_bytes(uint32_t fmt)
{
    switch (fmt) {
    case 0x00: case 0x01: case 0x0B: case 0x13: case 0x19: case 0x1F:
        return 1;
    case 0x02: case 0x03: case 0x04: case 0x05: case 0x10: case 0x11:
    case 0x1C: case 0x1D:
        return 2;
    default:
        return 4;
    }
}

/* Bytes between cube faces: one face with all its mip levels, rounded up to
 * the NV2A's 128-byte face alignment (xemu texture.c). */
static uint32_t tex_face_stride(const Texture *t)
{
    uint32_t w = t->width, h = t->height, lv, total = 0;
    uint32_t block = d3d8_format_dxt_block_bytes(t->color);
    uint32_t levels = t->levels ? t->levels : 1;

    if (!tex_size_from_format(t->color))
        return (t->pitch * t->height + 127u) & ~127u;
    for (lv = 0; lv < levels; lv++) {
        uint32_t lw = (w >> lv) ? (w >> lv) : 1, lh = (h >> lv) ? (h >> lv) : 1;
        total += block ? ((lw + 3) / 4) * ((lh + 3) / 4) * block
                       : lw * lh * tex_texel_bytes(t->color);
    }
    return (total + 127u) & ~127u;
}

/* One texel at normalised (swizzled/DXT) or texel (linear) coordinates, as
 * floats. An unusable stage reads white, so a missing texture multiplies
 * through instead of blacking the pixel out. */
static void rc_texel(const Texture *t, uint32_t face, float u, float v,
                     float out[4])
{
    uint32_t texel, mag = (t->filter >> 24) & 0xF, min = (t->filter >> 16) & 0xFF;
    if (tex_size_from_format(t->color)) {
        u *= (float)t->width;
        v *= (float)t->height;
    }
    /* TENT (bilinear) when the title asks for it, magnifying or minifying:
     * a 64x32 sky gradient stretched over the screen is blocks with nearest
     * texels and a gradient with four. MAG 2 is tent; MIN 2 is tent at LOD 0
     * and 4/6 the tent mip modes.
     * ponytail: level 0 only, no mip selection -- minified textures shimmer.
     * Add LOD from the screen-space derivative when that shows. */
    if (mag == 2 || min == 2 || min == 4 || min == 6) {
        float fu = u - 0.5f, fv = v - 0.5f, wu, wv, c[4][4];
        int32_t iu = (int32_t)floorf(fu), iv = (int32_t)floorf(fv), k, j;
        wu = fu - (float)iu;
        wv = fv - (float)iv;
        for (k = 0; k < 4; k++) {
            if (sample_tex(t, face, (uint32_t)(iu + (k & 1)),
                           (uint32_t)(iv + (k >> 1)), &texel))
                nv2a_rc_unpack(texel, c[k]);
            else
                c[k][0] = c[k][1] = c[k][2] = c[k][3] = 1.0f;
        }
        for (j = 0; j < 4; j++)
            out[j] = (c[0][j] * (1.0f - wu) + c[1][j] * wu) * (1.0f - wv)
                   + (c[2][j] * (1.0f - wu) + c[3][j] * wu) * wv;
        return;
    }
    if (sample_tex(t, face, (uint32_t)(int32_t)floorf(u),
                   (uint32_t)(int32_t)floorf(v), &texel))
        nv2a_rc_unpack(texel, out);
    else
        out[0] = out[1] = out[2] = out[3] = 1.0f;
}

/* What texture stage `st` contributes, by its SHADER_STAGE_PROGRAM mode
 * (xemu psh.c). Returns 0 when a clip-plane stage kills the pixel. */
static int rc_stage_fetch(int st, const float c[4], float out[4])
{
    const Texture *t = &s_gpu.texs[st];
    uint32_t mode = (s_gpu.rc.stage_program >> (st * 5)) & 0x1F, j;
    float q = c[3] != 0.0f ? c[3] : 1.0f;

    switch (mode) {
    case 0:                                       /* NONE */
        out[0] = out[1] = out[2] = 0.0f; out[3] = 1.0f;
        return 1;
    case 1: case 2:                               /* PROJECT2D / 3D */
        rc_texel(t, 0, c[0] / q, c[1] / q, out);
        return 1;
    case 3: {                                     /* CUBEMAP */
        float x = c[0], y = c[1], z = c[2];
        float ax = fabsf(x), ay = fabsf(y), az = fabsf(z), ma, sc, tc;
        uint32_t face;
        if (!t->cube) {
            rc_texel(t, 0, c[0], c[1], out);
            return 1;
        }
        if (ax >= ay && ax >= az) {
            face = x > 0 ? 0 : 1; ma = ax; sc = x > 0 ? -z : z; tc = -y;
        } else if (ay >= az) {
            face = y > 0 ? 2 : 3; ma = ay; sc = x; tc = y > 0 ? z : -z;
        } else {
            face = z > 0 ? 4 : 5; ma = az; sc = z > 0 ? x : -x; tc = -y;
        }
        if (ma == 0.0f)
            ma = 1.0f;
        rc_texel(t, face * tex_face_stride(t), (sc / ma + 1.0f) * 0.5f,
                 (tc / ma + 1.0f) * 0.5f, out);
        return 1;
    }
    case 4:                                       /* PASSTHRU */
        for (j = 0; j < 4; j++)
            out[j] = c[j] < 0.0f ? 0.0f : (c[j] > 1.0f ? 1.0f : c[j]);
        return 1;
    case 5:                                       /* CLIPPLANE */
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        for (j = 0; j < 4; j++) {
            int ge = (s_gpu.clip_plane_mode >> (st * 4 + j)) & 1;
            if (ge ? c[j] >= 0.0f : c[j] < 0.0f)
                return 0;
        }
        return 1;
    default:
        /* ponytail: bump-env and dot-product modes read zero; they are water
         * and bump effects -- add them when a title's look depends on one. */
        out[0] = out[1] = out[2] = out[3] = 0.0f;
        return 1;
    }
}

/* The fixed-function fog unit, per vertex, from the program's oFog.x
 * (xemu vsh.c). Fog disabled reads as factor 1: no fog. */
static float fog_factor(float d)
{
    float f, px = s_gpu.fog_param[0], py = s_gpu.fog_param[1];
    if (!s_gpu.fog_enable)
        return 1.0f;
    switch (s_gpu.fog_mode) {
    case 0x800: case 0x802:                       /* EXP, EXP_ABS */
        f = px + exp2f(d * py * 16.0f) - 1.5f;
        break;
    case 0x801: case 0x803:                       /* EXP2, EXP2_ABS */
        f = px + exp2f(-d * d * py * py * 32.0f) - 1.5f;
        break;
    default:                                      /* LINEAR, LINEAR_ABS */
        f = px + d * py - 1.0f;
        break;
    }
    if (s_gpu.fog_mode == 0x802 || s_gpu.fog_mode == 0x803
        || s_gpu.fog_mode == 0x804)
        f = fabsf(f);
    if (f != f)
        f = 1.0f;
    return f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
}

static int alpha_test_pass(float a)
{
    int v = (int)(a * 255.0f + 0.5f), r = (int)(s_gpu.alpha_ref & 0xFF);
    switch (s_gpu.alpha_func) {
    case 0x200: return 0;                         /* NEVER    */
    case 0x201: return v <  r;                    /* LESS     */
    case 0x202: return v == r;                    /* EQUAL    */
    case 0x203: return v <= r;                    /* LEQUAL   */
    case 0x204: return v >  r;                    /* GREATER  */
    case 0x205: return v != r;                    /* NOTEQUAL */
    case 0x206: return v >= r;                    /* GEQUAL   */
    default:    return 1;                         /* ALWAYS   */
    }
}

/* Everything a triangle's pixels need, computed once per triangle, so the
 * pixel loop can run over any subset of rows on any thread. */
typedef struct {
    uint8_t *mem;
    uint32_t bpp;
    const Nv2aVshOutput *va, *vb, *vc;
    const float *a, *b, *c;
    float iw[3], uv[3][2], stc[3][4][4], vfog[3], fogc[4], inv_area;
    float *zb;
    int minx, maxx, miny, maxy, use_rc, textured;
} XfTri;

typedef struct { uint64_t depth_fail, pixels; uint32_t zpass; } XfCount;

/* Rows y0, y0+step, ... < maxy of triangle T. */
static void xf_rows(const XfTri *T, int y0, int step, XfCount *cnt)
{
    const float *a = T->a, *b = T->b, *c = T->c;
    const Nv2aVshOutput *va = T->va, *vb = T->vb, *vc = T->vc;
    int x, y, k;

    for (y = y0; y < T->maxy; y += step) {
        for (x = T->minx; x < T->maxx; x++) {
            float px = (float)x + 0.5f, py = (float)y + 0.5f;
            float w0 = (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0]);
            float w1 = (c[0] - b[0]) * (py - b[1]) - (c[1] - b[1]) * (px - b[0]);
            float w2 = (a[0] - c[0]) * (py - c[1]) - (a[1] - c[1]) * (px - c[0]);
            float l0, l1, l2, z, col[4], pw;
            uint32_t argb;
            if (!((w0 >= 0 && w1 >= 0 && w2 >= 0)
               || (w0 <= 0 && w1 <= 0 && w2 <= 0)))
                continue;
            /* w1 is opposite a, w2 opposite b, w0 opposite c. */
            l0 = w1 * T->inv_area; l1 = w2 * T->inv_area; l2 = w0 * T->inv_area;
            z = l0 * a[2] + l1 * b[2] + l2 * c[2];
            {
                float *zp = T->zb ? &T->zb[(size_t)y * NV_ZBUF_W + x] : NULL;
                int shade = (s_gpu.color_mask & 0x01010101u) || s_gpu.alpha_test;
                /* Depth test, then shade, then alpha test, and only then the
                 * depth write: an alpha-tested texel that is cut away must
                 * not leave its depth behind (foliage, fences). */
                if (zp && s_gpu.depth_test && !depth_pass(z, *zp)) {
                    cnt->depth_fail++;
                    continue;
                }
                argb = 0;
                if (shade) {
                    for (k = 0; k < 4; k++)
                        col[k] = l0 * va->d0[k] + l1 * vb->d0[k] + l2 * vc->d0[k];
                    pw = l0 * T->iw[0] + l1 * T->iw[1] + l2 * T->iw[2];
                    if (T->use_rc) {
                        float d1[4], fog[4], t[4][4], out[4], tc[4];
                        int st, j, keep = 1;
                        for (k = 0; k < 4; k++)
                            d1[k] = l0 * va->d1[k] + l1 * vb->d1[k] + l2 * vc->d1[k];
                        fog[0] = T->fogc[0]; fog[1] = T->fogc[1]; fog[2] = T->fogc[2];
                        fog[3] = l0 * T->vfog[0] + l1 * T->vfog[1] + l2 * T->vfog[2];
                        for (st = 0; st < 4 && keep; st++) {
                            if (!((s_gpu.rc.stage_program >> (st * 5)) & 0x1F)) {
                                t[st][0] = t[st][1] = t[st][2] = 0.0f;
                                t[st][3] = 1.0f;
                                continue;
                            }
                            for (j = 0; j < 4; j++)
                                tc[j] = (l0 * T->stc[0][st][j] + l1 * T->stc[1][st][j]
                                       + l2 * T->stc[2][st][j]) / pw;
                            keep = rc_stage_fetch(st, tc, t[st]);
                        }
                        if (!keep)
                            continue;
                        nv2a_rc_eval(&s_gpu.rc, col, d1, fog,
                                     (const float (*)[4])t, out);
                        if (s_gpu.alpha_test && !alpha_test_pass(out[3]))
                            continue;
                        argb = pack_color(out);
                    } else {
                        argb = pack_color(col);
                        if (T->textured) {
                            uint32_t texel;
                            float tu, tv;
                            tu = (l0 * T->uv[0][0] + l1 * T->uv[1][0] + l2 * T->uv[2][0]) / pw;
                            tv = (l0 * T->uv[0][1] + l1 * T->uv[1][1] + l2 * T->uv[2][1]) / pw;
                            if (sample_texture((uint32_t)(int32_t)floorf(tu),
                                               (uint32_t)(int32_t)floorf(tv), &texel))
                                argb = modulate(texel, col);
                        }
                        if (s_gpu.alpha_test
                            && !alpha_test_pass((float)(argb >> 24) / 255.0f))
                            continue;
                    }
                }
                if (zp && s_gpu.depth_mask)
                    *zp = z;
                if (s_gpu.zpass_enable)
                    cnt->zpass++;
                if (!(s_gpu.color_mask & 0x01010101u))
                    continue;              /* colour writes off: depth only */
                cnt->pixels++;
            }
            put_pixel(T->mem, T->bpp, x, y, argb);
        }
    }
}

/* Worker threads for big triangles.
 *
 * The rasteriser is a software GPU, and a Burnout 3 frame is dominated by a
 * handful of full-screen passes -- composites, blurs, the menu backdrops --
 * each two triangles of 300,000 pixels through the register combiners. Those
 * split cleanly by row: every pixel reads only its own depth and colour, so
 * interleaved rows on N threads need no locking. Small triangles stay on the
 * executor thread, where waking workers would cost more than it saves.
 * RECOMP_RASTER_THREADS=<n> sets the count (1 = off); the default leaves a
 * few cores for the title and the host.
 * ponytail: s_gpu.pixels/pixel_max in put_pixel are unsynchronised stats and
 * may undercount; nothing depends on them. */
#define NV_RASTER_MAX_THREADS 16
#define NV_RASTER_MT_MIN_PIXELS 8192

/* Worker k owns the rows y with y % n == k, for every triangle of the run,
 * in submission order. Each pixel therefore sees its triangles in the order
 * the title drew them, whichever thread draws it. */
static void xf_rows_owned(const XfTri *tris, int ntris, int k, int n,
                          XfCount *cnt)
{
    int i;
    for (i = 0; i < ntris; i++) {
        int y0 = tris[i].miny + ((k - tris[i].miny) % n + n) % n;
        xf_rows(&tris[i], y0, n, cnt);
    }
}

#if defined(_WIN32)
static struct {
    int n;                                  /* threads incl. the caller */
    HANDLE start[NV_RASTER_MAX_THREADS], done;
    volatile LONG pending;
    const XfTri *tris;
    int ntris;
    XfCount cnt[NV_RASTER_MAX_THREADS];
} s_pool;

static DWORD WINAPI raster_worker(LPVOID arg)
{
    int k = (int)(intptr_t)arg;
    for (;;) {
        WaitForSingleObject(s_pool.start[k], INFINITE);
        memset(&s_pool.cnt[k], 0, sizeof s_pool.cnt[k]);
        xf_rows_owned(s_pool.tris, s_pool.ntris, k, s_pool.n, &s_pool.cnt[k]);
        if (InterlockedDecrement(&s_pool.pending) == 0)
            SetEvent(s_pool.done);
    }
    return 0;
}

static int raster_pool_size(void)
{
    static int init;
    if (!init) {
        const char *e = getenv("RECOMP_RASTER_THREADS");
        SYSTEM_INFO si;
        int n, k;
        init = 1;
        GetSystemInfo(&si);
        n = e ? atoi(e) : (int)si.dwNumberOfProcessors - 4;
        if (n < 1) n = 1;
        if (n > NV_RASTER_MAX_THREADS) n = NV_RASTER_MAX_THREADS;
        s_pool.n = n;
        if (n > 1) {
            s_pool.done = CreateEventA(NULL, FALSE, FALSE, NULL);
            for (k = 0; k < n - 1; k++) {
                s_pool.start[k] = CreateEventA(NULL, FALSE, FALSE, NULL);
                CloseHandle(CreateThread(NULL, 0, raster_worker,
                                         (LPVOID)(intptr_t)k, 0, NULL));
            }
        }
    }
    return s_pool.n;
}

static void xf_rows_parallel(const XfTri *T, int ntris, long px,
                             XfCount *total)
{
    int n = raster_pool_size(), k;

    if (n <= 1 || px < NV_RASTER_MT_MIN_PIXELS) {
        for (k = 0; k < ntris; k++)
            xf_rows(&T[k], T[k].miny, 1, total);
        return;
    }
    s_pool.tris = T;
    s_pool.ntris = ntris;
    s_pool.pending = n - 1;
    for (k = 0; k < n - 1; k++)
        SetEvent(s_pool.start[k]);
    {
        XfCount mine = {0, 0, 0};
        xf_rows_owned(T, ntris, n - 1, n, &mine);
        WaitForSingleObject(s_pool.done, INFINITE);
        total->depth_fail += mine.depth_fail;
        total->pixels += mine.pixels;
        total->zpass += mine.zpass;
    }
    for (k = 0; k < n - 1; k++) {
        total->depth_fail += s_pool.cnt[k].depth_fail;
        total->pixels += s_pool.cnt[k].pixels;
        total->zpass += s_pool.cnt[k].zpass;
    }
}
#else
/* The same pool on pthreads. A run is published by bumping gen under the
 * lock; each worker draws its rows once per generation and the last one to
 * finish wakes the caller. */
static struct {
    int n;                                  /* threads incl. the caller */
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    unsigned gen;
    int pending;
    const XfTri *tris;
    int ntris;
    XfCount cnt[NV_RASTER_MAX_THREADS];
} s_pool = { 0, PTHREAD_MUTEX_INITIALIZER, PTHREAD_COND_INITIALIZER,
             PTHREAD_COND_INITIALIZER, 0, 0, NULL, 0, {{0, 0, 0}} };

static void *raster_worker(void *arg)
{
    int k = (int)(intptr_t)arg;
    unsigned seen = 0;
    for (;;) {
        pthread_mutex_lock(&s_pool.mu);
        while (s_pool.gen == seen)
            pthread_cond_wait(&s_pool.go, &s_pool.mu);
        seen = s_pool.gen;
        pthread_mutex_unlock(&s_pool.mu);
        memset(&s_pool.cnt[k], 0, sizeof s_pool.cnt[k]);
        xf_rows_owned(s_pool.tris, s_pool.ntris, k, s_pool.n, &s_pool.cnt[k]);
        pthread_mutex_lock(&s_pool.mu);
        if (--s_pool.pending == 0)
            pthread_cond_signal(&s_pool.done);
        pthread_mutex_unlock(&s_pool.mu);
    }
    return NULL;
}

static int raster_pool_size(void)
{
    static int init;
    if (!init) {
        const char *e = getenv("RECOMP_RASTER_THREADS");
        long cpus = sysconf(_SC_NPROCESSORS_ONLN);
        int n, k;
        init = 1;
        n = e ? atoi(e) : (int)cpus - 4;
        if (n < 1) n = 1;
        if (n > NV_RASTER_MAX_THREADS) n = NV_RASTER_MAX_THREADS;
        s_pool.n = n;
        for (k = 0; k < n - 1; k++) {
            pthread_t t;
            if (pthread_create(&t, NULL, raster_worker, (void *)(intptr_t)k)) {
                s_pool.n = k + 1;           /* run with the workers we got */
                break;
            }
            pthread_detach(t);
        }
    }
    return s_pool.n;
}

static void xf_rows_parallel(const XfTri *T, int ntris, long px,
                             XfCount *total)
{
    int n = raster_pool_size(), k;

    if (n <= 1 || px < NV_RASTER_MT_MIN_PIXELS) {
        for (k = 0; k < ntris; k++)
            xf_rows(&T[k], T[k].miny, 1, total);
        return;
    }
    pthread_mutex_lock(&s_pool.mu);
    s_pool.tris = T;
    s_pool.ntris = ntris;
    s_pool.pending = n - 1;
    s_pool.gen++;
    pthread_cond_broadcast(&s_pool.go);
    pthread_mutex_unlock(&s_pool.mu);
    {
        XfCount mine = {0, 0, 0};
        xf_rows_owned(T, ntris, n - 1, n, &mine);
        pthread_mutex_lock(&s_pool.mu);
        while (s_pool.pending)
            pthread_cond_wait(&s_pool.done, &s_pool.mu);
        pthread_mutex_unlock(&s_pool.mu);
        total->depth_fail += mine.depth_fail;
        total->pixels += mine.pixels;
        total->zpass += mine.zpass;
    }
    for (k = 0; k < n - 1; k++) {
        total->depth_fail += s_pool.cnt[k].depth_fail;
        total->pixels += s_pool.cnt[k].pixels;
        total->zpass += s_pool.cnt[k].zpass;
    }
}
#endif

/* Triangles waiting for the end of their batch.
 *
 * A level is thousands of small triangles, each far below the size worth
 * waking the pool for, so they all drew on the executor thread while the
 * workers slept: Fallout: Brotherhood of Steel's first level ran at 5 fps
 * with the executor at 100% and every worker idle. Queuing a batch's
 * triangles and handing the whole run over at once costs one wake per batch.
 * GPU state cannot change inside a batch, so drawing later reads the same
 * state. The vertices are copied: near-plane clipping passes stack locals.
 * ponytail: a fixed-size queue flushed when full; 2048 covers a typical
 * batch, and a bigger one just splits into several runs. */
#define XF_QUEUE_MAX 2048
typedef struct { XfTri t; Nv2aVshOutput v[3]; } XfQueued;
static XfQueued *s_xfq;
static XfTri s_xfq_tris[XF_QUEUE_MAX];
static int s_xfq_n;
static long s_xfq_px;

static void xf_queue_flush(void)
{
    XfCount cnt = {0, 0, 0};
    int i;

    if (!s_xfq_n)
        return;
    for (i = 0; i < s_xfq_n; i++)
        s_xfq_tris[i] = s_xfq[i].t;
    xf_rows_parallel(s_xfq_tris, s_xfq_n, s_xfq_px, &cnt);
    s_gpu.xf_depth_fail += cnt.depth_fail;
    s_gpu.xf_pixels += cnt.pixels;
    s_gpu.zpass_count += cnt.zpass;
    s_xfq_n = 0;
    s_xfq_px = 0;
}

static void xf_queue_push(const XfTri *T)
{
    XfQueued *q;

    if (!s_xfq && !(s_xfq = (XfQueued *)malloc(XF_QUEUE_MAX * sizeof *s_xfq))) {
        XfCount cnt = {0, 0, 0};
        xf_rows_parallel(T, 1, 0, &cnt);
        return;
    }
    if (s_xfq_n == XF_QUEUE_MAX)
        xf_queue_flush();
    q = &s_xfq[s_xfq_n++];
    q->t = *T;
    q->v[0] = *T->va; q->v[1] = *T->vb; q->v[2] = *T->vc;
    q->t.va = &q->v[0]; q->t.vb = &q->v[1]; q->t.vc = &q->v[2];
    q->t.a = q->v[0].pos; q->t.b = q->v[1].pos; q->t.c = q->v[2].pos;
    s_xfq_px += (long)(T->maxx - T->minx) * (T->maxy - T->miny);
}

static void raster_xf_triangle(const Nv2aVshOutput *va, const Nv2aVshOutput *vb,
                               const Nv2aVshOutput *vc)
{
    XfTri T;
    XfCount cnt = {0, 0, 0};
    const Nv2aVshOutput *v[3];
    const float *a, *b, *c;
    float area, su = 1.0f, sv = 1.0f;
    int k;
    static int no_rc = -1;

    if (no_rc < 0)
        no_rc = getenv("RECOMP_NO_COMBINERS") != NULL;
    memset(&T, 0, sizeof T);
    T.mem = (uint8_t *)xbox_GetMemoryOffset();
    T.bpp = surface_bpp();
    T.textured = s_gpu.texs[0].valid && !s_xf_no_tex;
    T.use_rc = s_gpu.rc_seen && !no_rc;
    T.va = va; T.vb = vb; T.vc = vc;

    v[0] = va; v[1] = vb; v[2] = vc;
    a = va->pos; b = vb->pos; c = vc->pos;
    T.a = a; T.b = b; T.c = c;
    if (T.bpp != 4 && T.bpp != 2)
        return;
    if (a[3] <= 0.0f || b[3] <= 0.0f || c[3] <= 0.0f) {
        s_gpu.tris_behind++;
        return;
    }
    area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if (area == 0.0f || area != area) {
        s_gpu.xf_degenerate++;
        return;
    }
    if (backend_draws()) {                     /* a back end rasterises */
        Nv2aVertex *o = backend_slot();
        s_gpu.xf_backend++;
        if (o) {
            backend_from_xf(va, &o[0]);
            backend_from_xf(vb, &o[1]);
            backend_from_xf(vc, &o[2]);
            backend_ext_from_xf(va, &s_bext[s_bcount + 0]);
            backend_ext_from_xf(vb, &s_bext[s_bcount + 1]);
            backend_ext_from_xf(vc, &s_bext[s_bcount + 2]);
            s_bcount += 3;
        }
        return;
    }
    for (k = 0; k < 3; k++) {
        if (!s_gpu.xf_seeded)
            s_gpu.xf_min[k] = s_gpu.xf_max[k] = a[k];
        if (a[k] < s_gpu.xf_min[k]) s_gpu.xf_min[k] = a[k];
        if (a[k] > s_gpu.xf_max[k]) s_gpu.xf_max[k] = a[k];
    }
    s_gpu.xf_seeded = 1;
    if (!surface_begin_batch(T.mem))
        return;
    if (s_gpu.depth_test || s_gpu.depth_mask)
        T.zb = zbuf_current(1);
    if (tex_size_from_format(s_gpu.texs[0].color)) {
        su = (float)s_gpu.texs[0].width;
        sv = (float)s_gpu.texs[0].height;
    }
    for (k = 0; k < 3; k++) {
        T.iw[k] = 1.0f / v[k]->pos[3];
        T.uv[k][0] = v[k]->tex[0][0] * su * T.iw[k];
        T.uv[k][1] = v[k]->tex[0][1] * sv * T.iw[k];
    }
    if (T.use_rc) {
        int st, j;
        for (k = 0; k < 3; k++) {
            for (st = 0; st < 4; st++)
                for (j = 0; j < 4; j++)
                    T.stc[k][st][j] = v[k]->tex[st][j] * T.iw[k];
            T.vfog[k] = fog_factor(v[k]->fog[0]);
        }
        /* FOG_COLOR is R in bits 0-7, the reverse of a D3DCOLOR. */
        nv2a_rc_unpack(s_gpu.fog_color, T.fogc);
        { float r = T.fogc[2]; T.fogc[2] = T.fogc[0]; T.fogc[0] = r; }
    }

    T.minx = (int)floorf(fminf(a[0], fminf(b[0], c[0])));
    T.maxx = (int)ceilf (fmaxf(a[0], fmaxf(b[0], c[0])));
    T.miny = (int)floorf(fminf(a[1], fminf(b[1], c[1])));
    T.maxy = (int)ceilf (fmaxf(a[1], fmaxf(b[1], c[1])));
    if (T.minx < (int)s_gpu.clip_x) T.minx = (int)s_gpu.clip_x;
    if (T.miny < (int)s_gpu.clip_y) T.miny = (int)s_gpu.clip_y;
    if (T.maxx > (int)(s_gpu.clip_x + s_gpu.clip_w)) T.maxx = (int)(s_gpu.clip_x + s_gpu.clip_w);
    if (T.maxy > (int)(s_gpu.clip_y + s_gpu.clip_h)) T.maxy = (int)(s_gpu.clip_y + s_gpu.clip_h);
    if (T.maxx > NV_ZBUF_W) T.maxx = NV_ZBUF_W;
    if (T.maxy > NV_ZBUF_H) T.maxy = NV_ZBUF_H;
    if (T.minx >= T.maxx || T.miny >= T.maxy) {
        s_gpu.tris_skipped_offscreen++;
        s_gpu.xf_offscreen++;
        return;
    }
    s_gpu.xf_drawn++;
    T.inv_area = 1.0f / area;

    xf_queue_push(&T);
    (void)cnt;
    s_gpu.tris_drawn++;
    note_drawn();
}


/* Near-plane clipping.
 *
 * A triangle with a vertex behind the eye (w <= 0) used to be dropped whole.
 * That is invisible for distant geometry and ruinous close up: in a chase
 * view the road under the camera is exactly the set of triangles that reach
 * behind it, so the bottom of the frame showed a hole -- a quarter of every
 * race frame's triangles went this way.
 *
 * Clipping has to happen in clip space, but the D3D epilogue has already
 * divided x, y and z by w and applied the viewport, leaving w alone. Each
 * vertex is taken to (x*w, y*w, z*w, w): screen = clip / w * scale + offset
 * makes that an affine image of clip space, so clipping and interpolating
 * there is exact without knowing the scale. That matters: the viewport is
 * the title's own business -- c[58]/c[59] for most, but SSX 3's programs
 * keep it elsewhere and c[58] reads 0, which turned every clipped triangle
 * into a point. Everything else the vertex carries -- colours, fog, texture
 * coordinates -- is linear in clip space and is interpolated directly.
 *
 * The polygon is clipped against w = NV_CLIP_W and then the near plane
 * z = 0 (Sutherland-Hodgman), divided back by w, and fanned. The near plane
 * is screen z = the viewport's z offset (s_xf_o[2], 0 for D3D). Clipping at
 * w alone let geometry between the eye and the near plane through at huge
 * screen coordinates: torn streaks at the frame's edges. RECOMP_CLIP_NEAR_Z=0
 * clips at w only.
 * ponytail: near planes only; x/y/far fall to the rasteriser's bounds
 * check, which is correct, just slower for huge off-screen triangles. */
#define NV_CLIP_W 1e-3f

/* The z offset of the current batch's screen-space transform (the near
 * plane, see above), scaled like the vertices. Set by xf_set_viewport(). */
static float s_xf_o[3];

static void xf_lerp(const Nv2aVshOutput *a, const Nv2aVshOutput *b, float t,
                    Nv2aVshOutput *out)
{
    const float *pa = (const float *)a, *pb = (const float *)b;
    float *po = (float *)out;
    size_t i, n = sizeof(Nv2aVshOutput) / sizeof(float);
    for (i = 0; i < n; i++)
        po[i] = pa[i] + (pb[i] - pa[i]) * t;
}

/* Signed distance of a vertex in (x*w, y*w, z*w, w) to clip plane `pl`:
 * 0 is w = NV_CLIP_W, 1 the near plane. */
static float xf_clip_dist(const Nv2aVshOutput *v, int pl)
{
    return pl == 0 ? v->pos[3] - NV_CLIP_W : v->pos[2] - s_xf_o[2] * v->pos[3];
}

/* Sutherland-Hodgman: clip polygon in[0..n) against plane pl into out. */
static int xf_clip_poly(const Nv2aVshOutput *in, int n, int pl,
                        Nv2aVshOutput *out)
{
    int i, m = 0;
    for (i = 0; i < n; i++) {
        const Nv2aVshOutput *p = &in[i], *q = &in[(i + 1) % n];
        float dp = xf_clip_dist(p, pl), dq = xf_clip_dist(q, pl);
        if (dp >= 0.0f)
            out[m++] = *p;
        if ((dp >= 0.0f) != (dq >= 0.0f)) {
            Nv2aVshOutput *v = &out[m++];
            xf_lerp(p, q, dp / (dp - dq), v);
            /* Exactly on the plane: at w in the 1e4s the lerp's rounding is
             * bigger than NV_CLIP_W, and a w <= 0 divides to inf/NaN. */
            if (pl == 0)
                v->pos[3] = NV_CLIP_W;
            else
                v->pos[2] = s_xf_o[2] * v->pos[3];
        }
    }
    return m;
}

/* Clip at the near plane too, unless RECOMP_CLIP_NEAR_Z=0. */
static int clip_near_z(void)
{
    static int near_z = -1;

    if (near_z < 0) {
        const char *e = getenv("RECOMP_CLIP_NEAR_Z");
        near_z = !(e && e[0] == '0');
    }
    return near_z;
}

static void raster_xf_clipped(const Nv2aVshOutput *a, const Nv2aVshOutput *b,
                              const Nv2aVshOutput *c)
{
    const Nv2aVshOutput *in[3];
    Nv2aVshOutput p0[8], p1[8];
    int n = 3, i, j, pl, planes, inside = 1;

    planes = clip_near_z() ? 2 : 1;
    in[0] = a; in[1] = b; in[2] = c;
    for (i = 0; i < 3; i++) {
        p0[i] = *in[i];
        for (j = 0; j < 3; j++)
            p0[i].pos[j] = in[i]->pos[j] * in[i]->pos[3];
        for (pl = 0; pl < planes; pl++) {
            float d = xf_clip_dist(&p0[i], pl);
            if (d != d || d - d != 0.0f)
                return;                       /* not finite: no position at all */
            if (d < 0.0f)
                inside = 0;
        }
    }
    if (inside) {
        raster_xf_triangle(a, b, c);
        return;
    }
    n = xf_clip_poly(p0, n, 0, p1);
    if (planes > 1 && n)
        n = xf_clip_poly(p1, n, 1, p0);
    else
        memcpy(p0, p1, sizeof p1);
    if (n < 3) {
        s_gpu.tris_behind++;                  /* wholly clipped away */
        return;
    }
    /* Back to screen space: divide by the (now positive) w. */
    for (i = 0; i < n; i++)
        for (j = 0; j < 3; j++)
            p0[i].pos[j] /= p0[i].pos[3];
    for (i = 1; i + 1 < n; i++)
        raster_xf_triangle(&p0[0], &p0[i], &p0[i + 1]);
}

/* About 7 MB, so allocated by the first batch that transforms rather than
 * carried in every build that never turns the executor on. */
static Nv2aVshOutput *s_xf;

/* Does this batch run the title's vertex program? RECOMP_NO_VSH turns the
 * interpreter off (the batch then falls to the screen-space heuristics). */
static int batch_uses_program(void)
{
    static int no_vsh = -1;

    if (no_vsh < 0)
        no_vsh = getenv("RECOMP_NO_VSH") != NULL;
    return (s_gpu.xf_mode & 3) == 2 && !no_vsh;
}

static int transform_vertex(uint32_t index, Nv2aVshOutput *out)
{
    float in[NV2A_VSH_INPUTS][4];
    uint32_t a;

    if (!batch_uses_program())
        return ffp_vertex(index, out);
    for (a = 0; a < NV2A_VSH_INPUTS; a++) {
        /* An attribute with no array (size 0) reads its current value, the
         * one the SET_VERTEX_DATA* methods left -- as the hardware does --
         * not a fixed 0,0,0,1. SSX 3's sprite program passes its 4x4
         * transforms in v8..v15 this way, set per batch with
         * SET_VERTEX_DATA4F; reading 0,0,0,1 there sent every vertex of
         * its front end to the viewport offset. imm_attr starts at 0,0,0,1,
         * so an attribute nobody set still reads the old default. */
        if (!s_gpu.attr[a].size && a < NV_VERTEX_ATTRS)
            memcpy(in[a], s_gpu.imm_attr[a], sizeof in[a]);
        else
            fetch_attr(&s_gpu.attr[a], index, in[a]);   /* absent: 0,0,0,1 */
    }
    if (!nv2a_vsh_run((const float (*)[4])in, out))
        return 0;
    /* oPos.w == 0 comes from a program that never divided by w: x, y and z
     * are already surface units. The hardware draws such a vertex (xemu
     * clamps w away from zero, in front of the eye), but raster_xf_clipped
     * would count it behind the eye. w = 1 draws it at the same place and
     * keeps 1/w finite. -0 stays behind the eye and is clipped, as on xemu. */
    if (out->pos[3] == 0.0f && !signbit(out->pos[3]))
        out->pos[3] = 1.0f;
    /* The program's viewport is in logical pixels; the surface may be larger
     * (anti-aliasing). */
    out->pos[0] *= s_gpu.aa_sx;
    out->pos[1] *= s_gpu.aa_sy;
    return 1;
}

static void xf_set_viewport(void)
{
    const float *of = nv2a_vsh_constant(59);

    s_xf_o[0] = of[0] * s_gpu.aa_sx;
    s_xf_o[1] = of[1] * s_gpu.aa_sy;
    s_xf_o[2] = of[2];
}

/* The report's per-batch tallies, for either transform path: blend pairs,
 * attribute formats, texture use. */
static void batch_note_state(void)
{
    uint32_t i;

    if (s_gpu.blend_enable) {
        uint32_t pair = s_gpu.blend_sfactor << 16 | (s_gpu.blend_dfactor & 0xFFFF);
        int j;
        for (j = 0; j < s_gpu.blend_npairs && s_gpu.blend_pairs[j] != pair; j++)
            ;
        if (j == s_gpu.blend_npairs && j < 16)
            s_gpu.blend_pairs[s_gpu.blend_npairs++] = pair;
    }
    for (i = 0; i < NV2A_VSH_INPUTS; i++) {
        const VertexAttr *at = &s_gpu.attr[i];
        uint32_t f = at->type | (at->size << 4) | (i << 8), j;
        if (!at->size || !at->stride)
            continue;
        for (j = 0; j < (uint32_t)s_gpu.xf_nfmt && s_gpu.xf_fmt[j] != f; j++)
            ;
        if (j == (uint32_t)s_gpu.xf_nfmt && s_gpu.xf_nfmt < 16)
            s_gpu.xf_fmt[s_gpu.xf_nfmt++] = f;
    }
    if (s_gpu.texs[0].valid)
        note_texture_use();
}

/* ---- Raw draws: the back end transforms (Nv2aRawGeometry) ----------------
 *
 * RECOMP_GPU_XF=1 (or ff) offers fixed-function batches to a back end's
 * draw_raw() untransformed; unset or 0, none are. Whatever the back end
 * declines, and every batch while it is off, goes through the CPU transform
 * below as before. Vertex-program batches always do. */
enum { RAW_D_PRIM, RAW_D_RANGE, RAW_D_SPAN, RAW_D_BACKEND, RAW_D_PROGRAM, RAW_D_N };
static const char *const k_raw_decline[RAW_D_N] = {
    "points/lines", "index range", "attribute span", "back end", "program (no FINAL / writes c[])"
};
static struct {
    uint32_t ff_batches, ff_tris, ff_verts, cpu_batches;
    uint32_t vp_batches, vp_tris, vp_verts, vp_cpu_batches;
    uint32_t vp2d_batches, ext_batches, ext_verts;  /* screen-space ones; extent() */
    uint32_t vp_check_2d, vp_check_behind;  /* checked: w0 = 1, w0 <= 0 */
    float vp_worst[3], vp_worst_at[3];  /* failing: largest |diff| (and |value|) of
                                           position, colour/fog, texture coordinate */
    uint32_t vp_checked, vp_check_verts, vp_mismatch_batches, vp_mismatch_verts;
    uint32_t declined[RAW_D_N];
    /* RECOMP_GPU_XF_CHECK */
    uint32_t checked, check_verts, mismatch_batches, mismatch_verts, cpu_aborts;
    uint32_t eye_plane;
} s_raw;

/* RECOMP_GPU_XF: 1 or ff (fixed function), vp (vertex programs), all (both). */
static int s_raw_on = -1;              /* bit 0 fixed function, bit 1 programs */

static int raw_mode_bits(void)
{
    if (s_raw_on < 0) {
        const char *e = getenv("RECOMP_GPU_XF");
        s_raw_on = !e ? 0 : (!strcmp(e, "1") || !strcmp(e, "ff")) ? 1
                 : !strcmp(e, "vp") ? 2 : !strcmp(e, "all") ? 3 : 0;
        if (s_raw_on)
            fprintf(stderr, "[GPU] raw draws (RECOMP_GPU_XF=%s): the back end"
                    " transforms %s\n", e, s_raw_on == 3 ? "fixed-function and vertex-program batches"
                    : s_raw_on == 2 ? "vertex-program batches" : "fixed-function batches");
    }
    return s_backend && s_backend->draw_raw ? s_raw_on : 0;
}

static int raw_xf_enabled(void) { return raw_mode_bits() & 1; }
static int raw_vp_enabled(void) { return raw_mode_bits() & 2; }

/* Can fetch_attr read this attribute at all? For an array batch the offset
 * is a guest address, 0 meaning none; for an inline batch it is a byte
 * offset into the payload, and attribute 0 legitimately starts at 0. */
static int attr_usable(const VertexAttr *a)
{
    if (!a->size || !a->stride || (!a->offset && !s_gpu.inline_active))
        return 0;
    switch (a->type) {
    case 0: case 1: case 2: case 4: case 5: case 6:
        return 1;
    default:
        return 0;
    }
}

/* Describe attribute slot `a` for the vertices min..max: the guest stream,
 * or the constant fetch_attr's failure leaves (0,0,0,1). Returns 0 when the
 * stream is there but [min, max] runs outside guest memory -- the CPU path
 * fails such vertices one at a time, which a stream cannot express. */
static int raw_attrib(uint32_t a, uint32_t min, uint32_t max, Nv2aAttrib *out)
{
    const VertexAttr *va = &s_gpu.attr[a];
    uint64_t at;
    uint32_t bytes;

    memset(out, 0, sizeof *out);
    out->value[3] = 1.0f;
    if (!attr_usable(va))
        return 1;
    at = (uint64_t)va->offset + (uint64_t)min * va->stride;
    bytes = (max - min) * va->stride + attr_elem_bytes(va);
    if (s_gpu.inline_active) {
        /* An inline batch (DrawPrimitiveUP): the vertices are the payload
         * buffered between BEGIN and END, as raw_vp_attrib reads them. These
         * used to be declined here ("attribute span") and transformed on the
         * CPU one vertex at a time -- VC3's comm-window faces, a fifth of the
         * executor's time in the mission intro. */
        if (at + bytes > (uint64_t)s_gpu.inline_count * 4)
            return 0;
        out->data = (const uint8_t *)s_gpu.inline_buf + at;
    } else {
        if (!guest_span_ok(at, bytes))
            return 0;
        out->data = (const uint8_t *)xbox_GetMemoryOffset() + at;
        out->guest_va = (uint32_t)at;
    }
    out->type = va->type;
    out->size = va->size < 4 ? va->size : 4;
    out->stride = va->stride;
    out->bytes = bytes;
    return 1;
}

/* Everything ffp_vertex() decides per vertex that is in fact fixed for the
 * batch -- which matrix, which env switch, which attribute is the colour --
 * decided once here, so the back end's shader holds no policy. Kept in step
 * with ffp_vertex, ffp_skinned_clip, ffp_eye, lit_color and ffp_texgen. */
static void ffp_pack_state(Nv2aFixedState *f)
{
    static int skin_off = -1, unskinned_composite = -1, methods_only = -1;
    const float *p = (const float *)&s_reg[0x0440 / 4];
    uint32_t mode = s_reg[0x0328 / 4], mask = s_reg[0x03BC / 4];
    uint32_t colmat = s_reg[0x0298 / 4], st, c;
    int i, k;

    if (skin_off < 0) {
        const char *e = getenv("RECOMP_FFP_SKIN");
        skin_off = e && e[0] == '0';
        unskinned_composite = getenv("RECOMP_FFP_MVP") == NULL;
        methods_only = getenv("RECOMP_FFP_CMAT_METHODS") != NULL;
    }
    memset(f, 0, sizeof *f);
    if (methods_only)
        memcpy(f->composite, s_gpu.composite, sizeof f->composite);
    else
        for (i = 0; i < 4; i++)
            memcpy(&f->composite[4 * i], nv2a_vsh_constant((uint32_t)i), 16);
    for (k = 0; k < 4; k++)
        memcpy(f->mv[k], &s_reg[(0x0480 + 0x40 * k) / 4], sizeof f->mv[k]);
    /* As ffp_skinned_clip: an all-zero projection means the composite's. */
    for (i = 0; i < 16 && p[i] == 0.0f; i++)
        ;
    if (i == 16)
        for (i = 0; i < 4; i++)
            memcpy(&f->proj[4 * i], nv2a_vsh_constant((uint32_t)i), 16);
    else
        memcpy(f->proj, p, sizeof f->proj);
    memcpy(f->c59, nv2a_vsh_constant(59), sizeof f->c59);
    f->use_composite = mode > 6 || skin_off || (!mode && unskinned_composite);
    f->skin_mode = mode <= 6 ? mode : 0;

    f->color_slot = (uint32_t)(color_attr() - s_gpu.attr);
    f->tex0_slot = (uint32_t)(texcoord_attr() - s_gpu.attr);
    f->has_normal = attr_usable(&s_gpu.attr[2]);
    f->has_color = attr_usable(&s_gpu.attr[f->color_slot]);

    f->lighting = s_reg[0x0314 / 4] && f->has_normal;
    f->colmat_amb = ((colmat >> 2) & 3) == 1;
    f->colmat_dif = ((colmat >> 4) & 3) == 1;
    f->flip_normals = (uint32_t)ffp_flip_normals();
    f->scene_amb[0] = reg_f(0x0A10);
    f->scene_amb[1] = reg_f(0x0A14);
    f->scene_amb[2] = reg_f(0x0A18);
    f->mat_alpha = reg_f(0x03B4);
    for (i = 0; i < NV_LIGHTS; i++) {
        uint32_t b = 0x1000 + (uint32_t)i * 0x80;
        float *l = f->light[i];
        f->light_kind[i] = (mask >> (2 * i)) & 3;
        for (k = 0; k < 3; k++) {
            l[0 + k]  = reg_f(b + 0x00 + 4 * (uint32_t)k);     /* ambient */
            l[4 + k]  = reg_f(b + 0x0C + 4 * (uint32_t)k);     /* diffuse */
            l[8 + k]  = reg_f(b + 0x34 + 4 * (uint32_t)k);     /* infinite direction */
            l[12 + k] = reg_f(b + 0x5C + 4 * (uint32_t)k);     /* local position */
            l[16 + k] = reg_f(b + 0x68 + 4 * (uint32_t)k);     /* attenuation */
        }
        l[3] = reg_f(b + 0x24);                                /* range */
    }
    for (st = 0; st < 4; st++) {
        int any = 0, normal = 0;
        for (c = 0; c < 4; c++) {
            uint32_t m = s_reg[(0x03C0 + 0x10 * st + 4 * c) / 4];
            f->texgen[st][c] = m;
            if (m == 0x8511 || m == 0x8512 || m == 0x2402)
                any = normal = 1;
            else if (m == 0x2400 || m == 0x2401)     /* EYE_ / OBJECT_LINEAR */
                any = 1;
        }
        /* the linear modes need no normal: a plane dotted with the eye-space
         * or object position (HOTD3's lamps project their light this way --
         * without them its lamp-lit rooms were black) */
        f->texgen_on[st] = any && (!normal || f->has_normal);
        /* SET_TEXGEN_PLANE_S/T/R/Q: 0x840 + 0x40 a stage, 0x10 a coordinate */
        memcpy(f->texgen_plane[st], &s_reg[(0x0840 + 0x40 * st) / 4], sizeof f->texgen_plane[st]);
        f->texmat_on[st] = s_reg[(0x0420 + 4 * st) / 4] != 0;
        memcpy(f->texmat[st], &s_reg[(0x06C0 + 0x40 * st) / 4], sizeof f->texmat[st]);
    }
}

static void raw_dump_state(const Nv2aFixedState *f)
{
    int i;

    fprintf(stderr, "[XFCHK]   ff: skin %u composite %u lighting %u (colmat %u/%u flip %u)"
            " colour v%u%s tex0 v%u normal %u texgen %u%u%u%u texmat %u%u%u%u"
            " c59 %g %g %g %g\n",
            f->skin_mode, f->use_composite, f->lighting, f->colmat_amb, f->colmat_dif,
            f->flip_normals, f->color_slot, f->has_color ? "" : "(none)", f->tex0_slot,
            f->has_normal, f->texgen_on[0], f->texgen_on[1], f->texgen_on[2],
            f->texgen_on[3], f->texmat_on[0], f->texmat_on[1], f->texmat_on[2],
            f->texmat_on[3], f->c59[0], f->c59[1], f->c59[2], f->c59[3]);
    for (i = 0; i < 4; i++)
        fprintf(stderr, "[XFCHK]   comp %9.4g %9.4g %9.4g %9.4g | proj %9.4g %9.4g %9.4g %9.4g"
                " | mv0 %9.4g %9.4g %9.4g %9.4g\n",
                f->composite[4 * i], f->composite[4 * i + 1], f->composite[4 * i + 2],
                f->composite[4 * i + 3], f->proj[4 * i], f->proj[4 * i + 1],
                f->proj[4 * i + 2], f->proj[4 * i + 3], f->mv[0][4 * i],
                f->mv[0][4 * i + 1], f->mv[0][4 * i + 2], f->mv[0][4 * i + 3]);
}

static int raw_close(float a, float b, float rel, float abs_tol)
{
    float d = fabsf(a - b), m = fabsf(a) > fabsf(b) ? fabsf(a) : fabsf(b);

    if (a != a || b != b)
        return a != a && b != b;
    return d <= abs_tol || d <= rel * m;
}

/* RECOMP_GPU_XF_CHECK: transform the batch on the CPU as well and compare,
 * vertex by vertex, with what the back end's shader produced (check_out):
 * a translation bug shows here apart from any rasterisation difference. */
/* Both the submitted GPU draw and CPU checker must read the same bytes.
 * The guest producer can overwrite a vertex buffer while a checked draw
 * drains the GL thread, even though the executor itself is synchronous. */
static int raw_check_snapshot(Nv2aRawGeometry *g)
{
    static uint8_t *data;
    static size_t capacity;
    size_t bytes = 0, at = 0;
    uint32_t slot;
    for (slot = 0; slot < NV_VERTEX_ATTRS; slot++)
        if (g->attr[slot].data)
            bytes += ((size_t)g->attr[slot].bytes + 15) & ~(size_t)15;
    if (bytes > capacity) {
        uint8_t *next = (uint8_t *)realloc(data, bytes);
        if (!next)
            return 0;
        data = next;
        capacity = bytes;
    }
    for (slot = 0; slot < NV_VERTEX_ATTRS; slot++)
        if (g->attr[slot].data) {
            memcpy(data + at, g->attr[slot].data, g->attr[slot].bytes);
            g->attr[slot].data = data + at;
            at += ((size_t)g->attr[slot].bytes + 15) & ~(size_t)15;
        }
    return 1;
}

/* Bounded cumulative samples per surface/kind. Called only after a valid
 * GPU capture and a complete CPU transform of the immutable input snapshot.
 * Counts are indexed vertex references (duplicates included), not unique
 * mesh vertices, and describe sampled batches rather than the whole scene. */
static void raw_check_span(const Nv2aRawGeometry *g, const Nv2aSurface *surf)
{
    static struct {
        uint32_t va, kind, width, height, batches;
        float aa_x, aa_y;
        Nv2aCheckSpan span;
    } table[16];
    static unsigned entries;
    static unsigned char code[65536];
    unsigned slot, i;
    float ax = g->aa_sx > 0 ? g->aa_sx : 1;
    float ay = g->aa_sy > 0 ? g->aa_sy : 1;
    float width = surf->width / ax, height = surf->height / ay;
    Nv2aCheckSpan *span;
    for (slot = 0; slot < entries; slot++)
        if (table[slot].va == surf->color_va && table[slot].kind == g->kind
            && table[slot].width == surf->width && table[slot].height == surf->height
            && table[slot].aa_x == ax && table[slot].aa_y == ay)
            break;
    if (slot == entries) {
        if (entries == 16) return;
        entries++;
        table[slot].va = surf->color_va;
        table[slot].kind = g->kind;
        table[slot].width = surf->width;
        table[slot].height = surf->height;
        table[slot].aa_x = ax;
        table[slot].aa_y = ay;
    }
    span = &table[slot].span;
    memset(code, 16, sizeof code);
    for (i = 0; i < s_gpu.idx_count; i++) {
        const float *p = s_xf[i].pos;
        float logical[4] = {p[0] / ax, p[1] / ay, p[2], p[3]};
        uint32_t index = s_gpu.idx[i] - g->min_index;
        nv2a_check_span_vertex(span, logical, width, height);
        if (index < 65536)
            code[index] = (unsigned char)nv2a_check_outcode(logical, width, height);
    }
    for (i = 0; i + 2 < g->index_count; i += g->prim == 5 ? 3 : 1) {
        unsigned a = g->prim == 7 ? 0 : i;
        nv2a_check_span_triangle(span, code[g->indices[a]],
                                 code[g->indices[i + 1]], code[g->indices[i + 2]]);
    }
    table[slot].batches++;
    if (table[slot].batches & (table[slot].batches - 1)) return;
    fprintf(stderr, "[XFSPAN] target %08X kind %s logical %.0fx%.0f sampled-batches %u"
            " refs %llu invalid %llu nonforward %llu positive %llu clip-w %.9g..%.9g"
            " w>2000 %llu xy-outside %llu triangles inside/outside/crossing/invalid %llu/%llu/%llu/%llu\n",
            surf->color_va, g->kind == NV2A_RAW_PROGRAM ? "VP" : "FFP", width, height,
            table[slot].batches, (unsigned long long)span->refs,
            (unsigned long long)span->invalid, (unsigned long long)span->nonforward,
            (unsigned long long)span->positive, span->wmin, span->wmax,
            (unsigned long long)span->over2000, (unsigned long long)span->outside,
            (unsigned long long)span->tri_inside, (unsigned long long)span->tri_outside,
            (unsigned long long)span->tri_crossing, (unsigned long long)span->tri_invalid);
}

static void raw_check(const Nv2aRawGeometry *g, const Nv2aSurface *surf, const float *gpu)
{
    static int logged_batches;
    uint32_t i, k, bad = 0;
    int logged = 0;

    if (g->check_valid && !*g->check_valid) {
        static uint32_t missing;
        if (++missing <= 8 || (missing & (missing - 1)) == 0)
            fprintf(stderr, "[XFCHK] capture not produced; skipped (%u so far)\n", missing);
        return;
    }
    if (!s_xf && !(s_xf = (Nv2aVshOutput *)calloc(NV_MAX_INDICES, sizeof *s_xf)))
        return;
    s_raw.checked++;
    s_check_geometry = g;
    for (i = 0; i < s_gpu.idx_count; i++)
        if (!transform_vertex(s_gpu.idx[i], &s_xf[i])) {
            /* The CPU drops the whole batch for one vertex at w = 0; the
             * shader clips only the triangles touching it. */
            s_raw.cpu_aborts++;
            s_check_geometry = NULL;
            return;
        }
    s_check_geometry = NULL;
    raw_check_span(g, surf);
    for (i = 0; i < s_gpu.idx_count; i++) {
        const Nv2aVshOutput *c = &s_xf[i];
        const float *o = gpu + (size_t)(s_gpu.idx[i] - g->min_index) * NV2A_RAW_CHECK_FLOATS;
        float want[NV2A_RAW_CHECK_FLOATS];
        int ok = 1;

        memcpy(&want[0], c->pos, 16);
        memcpy(&want[4], c->d0, 16);
        memcpy(&want[8], c->d1, 16);
        want[12] = fog_factor(c->fog[0]);
        memcpy(&want[13], c->tex, 64);
        s_raw.check_verts++;
        /* Position: pixels, z, w. A vertex at the eye plane (|w| small,
         * clipped away by both) divides float rounding in the matrix rows
         * -- 1e9 terms cancelling in VC3's composite -- into millions of
         * pixels; it is counted, not compared. */
        if (fabsf(want[3]) < 1e-2f || fabsf(o[3]) < 1e-2f)
            s_raw.eye_plane++;
        else
            for (k = 0; k < 4 && ok; k++)
                ok = raw_close(o[k], want[k], 1e-4f, k < 2 ? 1e-2f : 1e-6f);
        for (k = 4; k < 13 && ok; k++)         /* colours, fog: 8 bits */
            ok = raw_close(o[k], want[k], 0.0f, 1.0f / 255.0f);
        for (k = 13; k < NV2A_RAW_CHECK_FLOATS && ok; k++)
            ok = raw_close(o[k], want[k], 1e-4f, 1e-5f);
        if (ok)
            continue;
        bad++;
        if (g->kind == NV2A_RAW_PROGRAM)      /* the worst failing output, per kind */
            for (k = 0; k < NV2A_RAW_CHECK_FLOATS; k++) {
                int pass = k < 4 ? (fabsf(want[3]) < 1e-2f || fabsf(o[3]) < 1e-2f
                                    || raw_close(o[k], want[k], 1e-4f, k < 2 ? 1e-2f : 1e-6f))
                         : k < 13 ? raw_close(o[k], want[k], 0.0f, 1.0f / 255.0f)
                                  : raw_close(o[k], want[k], 1e-4f, 1e-5f);
                float d = fabsf(o[k] - want[k]);
                int c = k < 4 ? 0 : k < 13 ? 1 : 2;
                if (!pass && d == d && d > s_raw.vp_worst[c]) {
                    s_raw.vp_worst[c] = d;
                    s_raw.vp_worst_at[c] = fabsf(want[k]);
                }
            }
        if (logged_batches < 16 && logged < 3) {
            logged++;
            fprintf(stderr, "[XFCHK] batch %u index %u (vertex %u):\n", s_raw.ff_batches,
                    i, s_gpu.idx[i]);
            fprintf(stderr, "[XFCHK]   cpu pos %g %g %g %g d0 %g %g %g %g fog %g"
                    " t0 %g %g %g %g t1 %g %g %g %g\n", want[0], want[1], want[2], want[3],
                    want[4], want[5], want[6], want[7], want[12], want[13], want[14],
                    want[15], want[16], want[17], want[18], want[19], want[20]);
            fprintf(stderr, "[XFCHK]   gpu pos %g %g %g %g d0 %g %g %g %g fog %g"
                    " t0 %g %g %g %g t1 %g %g %g %g\n", o[0], o[1], o[2], o[3],
                    o[4], o[5], o[6], o[7], o[12], o[13], o[14], o[15], o[16], o[17],
                    o[18], o[19], o[20]);
        }
    }
    if (g->kind == NV2A_RAW_PROGRAM) {
        s_raw.vp_checked++;
        s_raw.vp_check_verts += s_gpu.idx_count;
        if (g->w0 == 1.0f)
            s_raw.vp_check_2d++;
        else if (!(g->w0 > 0.0f))
            s_raw.vp_check_behind++;
        if (bad) {
            s_raw.vp_mismatch_batches++;
            s_raw.vp_mismatch_verts += bad;
        }
    }
    if (bad) {
        s_raw.mismatch_batches++;
        s_raw.mismatch_verts += bad;
        if (logged_batches++ < 16) {
            fprintf(stderr, "[XFCHK] %s batch %u: %u of %u vertices differ\n",
                    g->kind == NV2A_RAW_PROGRAM ? "program" : "fixed-function",
                    g->kind == NV2A_RAW_PROGRAM ? s_raw.vp_batches : s_raw.ff_batches,
                    bad, s_gpu.idx_count);
            if (g->ff)
                raw_dump_state(g->ff);
            else
                fprintf(stderr, "[XFCHK]   program at slot %u, %u instructions, hash %016llx"
                        " (RECOMP_VSH_DUMP=1 disassembles it)\n", g->program_start,
                        g->program_len, (unsigned long long)g->program_hash);
        }
    }
}

/* The batch's indices for a raw draw: rebased to the lowest, quads split as
 * raster_batch_program splits them. Returns -1, or the decline reason. */
static int raw_indices(uint16_t *ridx, uint32_t *prim_out, uint32_t *count_out,
                       uint32_t *lo_out, uint32_t *hi_out)
{
    uint32_t n = s_gpu.idx_count, i, lo, hi, prim, count = 0;

    switch (s_gpu.prim) {
    case NV_PRIM_TRIANGLES:
    case NV_PRIM_QUADS:
    case NV_PRIM_QUAD_STRIP:     prim = NV_PRIM_TRIANGLES;      break;
    case NV_PRIM_TRIANGLE_STRIP: prim = NV_PRIM_TRIANGLE_STRIP; break;
    case NV_PRIM_TRIANGLE_FAN:
    case NV_PRIM_POLYGON:        prim = NV_PRIM_TRIANGLE_FAN;   break;
    default:
        return RAW_D_PRIM;
    }
    lo = hi = s_gpu.idx[0];
    for (i = 1; i < n; i++) {
        uint32_t v = s_gpu.idx[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    if (hi - lo >= 65536u) {
        return RAW_D_RANGE;
    }
    /* Indices rebased to lo; quads split as raster_batch_program splits them. */
    if (s_gpu.prim == NV_PRIM_QUADS) {
        for (i = 0; i + 3 < n; i += 4) {
            ridx[count++] = (uint16_t)(s_gpu.idx[i] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 1] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 2] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 2] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 3] - lo);
        }
    } else if (s_gpu.prim == NV_PRIM_QUAD_STRIP) {
        for (i = 0; i + 3 < n; i += 2) {
            ridx[count++] = (uint16_t)(s_gpu.idx[i] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 1] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 3] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 3] - lo);
            ridx[count++] = (uint16_t)(s_gpu.idx[i + 2] - lo);
        }
    } else {
        count = prim == NV_PRIM_TRIANGLES ? n / 3 * 3 : n;
        for (i = 0; i < count; i++)
            ridx[i] = (uint16_t)(s_gpu.idx[i] - lo);
    }
    if (count < 3) {
        return RAW_D_PRIM;
    }
    *prim_out = prim;
    *count_out = count;
    *lo_out = lo;
    *hi_out = hi;
    return -1;
}

/* Offer the batch to the back end untransformed. Returns 1 when it has been
 * drawn, 0 to transform it on the CPU instead. */
static int try_draw_raw(void)
{
    static uint16_t *ridx;
    static float *check_buf;
    static int check_n = -1;
    uint32_t i, lo, hi, prim, count = 0, tris;
    Nv2aFixedState ff;
    Nv2aRawGeometry g;
    Nv2aSurface surf;
    Nv2aRenderState rs;
    Nv2aTexture tex, stex[4];
    Nv2aBatch batch;
    const VertexAttr *tc;
    int check = 0;
    uint32_t capture_valid = 0;
    uint64_t t0 = prof_on() ? xbox_HostNowNs() : 0;

    if (!ridx && !(ridx = (uint16_t *)malloc((NV_MAX_INDICES / 4 * 6 + 8) * sizeof *ridx)))
        return 0;
    {   /* RECOMP_INLINE_RAW=0: inline batches stay on the CPU, as before */
        static int inline_raw = -1;
        if (inline_raw < 0) {
            const char *e = getenv("RECOMP_INLINE_RAW");
            inline_raw = !(e && e[0] == '0');
        }
        if (s_gpu.inline_active && !inline_raw) {
            s_raw.declined[RAW_D_SPAN]++;
            return 0;
        }
    }
    /* The position must be readable, or the CPU path drops the batch. */
    if (!attr_usable(&s_gpu.attr[0])) {
        s_raw.declined[RAW_D_SPAN]++;
        return 0;
    }
    {
        int why = raw_indices(ridx, &prim, &count, &lo, &hi);
        if (why >= 0) {
            s_raw.declined[why]++;
            return 0;
        }
    }
    tris = prim == NV_PRIM_TRIANGLES ? count / 3 : count - 2;

    ffp_pack_state(&ff);
    memset(&g, 0, sizeof g);
    for (i = 0; i < NV_VERTEX_ATTRS; i++) {
        int used = i == 0 || (i == 1 && ff.skin_mode) || (i == 2 && ff.has_normal)
                || i == ff.color_slot || i == ff.tex0_slot || (i >= 10 && i <= 12);
        if (!raw_attrib(i, lo, hi, &g.attr[i])) {
            if (used) {
                s_raw.declined[RAW_D_SPAN]++;
                return 0;
            }
            memset(&g.attr[i], 0, sizeof g.attr[i]);
            g.attr[i].value[3] = 1.0f;
        }
    }
    g.prim = prim;
    g.indices = ridx;
    g.index_count = count;
    g.min_index = lo;
    g.max_index = hi;
    g.kind = NV2A_RAW_FIXED;
    g.ff = &ff;
    g.aa_sx = s_gpu.aa_sx;
    g.aa_sy = s_gpu.aa_sy;
    g.vp_off_z = ff.c59[2];
    g.near_z = (uint32_t)clip_near_z();
    g.fog_enable = s_gpu.fog_enable;
    g.fog_mode = s_gpu.fog_mode;
    g.fog_param[0] = s_gpu.fog_param[0];
    g.fog_param[1] = s_gpu.fog_param[1];
    g.uv_scale0[0] = g.uv_scale0[1] = 1.0f;
    if (tex_size_from_format(s_gpu.texs[0].color)) {
        g.uv_scale0[0] = (float)s_gpu.texs[0].width;
        g.uv_scale0[1] = (float)s_gpu.texs[0].height;
    }

    if (check_n < 0) {
        const char *e = getenv("RECOMP_GPU_XF_CHECK");
        check_n = e ? atoi(e) : 0;
    }
    if (check_n > 0 && (s_raw.ff_batches < (uint32_t)check_n
                        || s_raw.ff_batches % 1000 == 0)) {
        if (!check_buf)
            check_buf = (float *)malloc((size_t)65536 * NV2A_RAW_CHECK_FLOATS
                                        * sizeof *check_buf);
        if (check_buf) {
            g.check_out = check_buf;
            g.check_valid = &capture_valid;
            check = 1;
        }
    }

    /* As raster_batch_program: no texture coordinates, no texture. */
    tc = texcoord_attr();
    s_xf_no_tex = !(tc->offset && tc->stride);
    backend_batch_init(&batch, &surf, &rs, &tex, stex, !s_xf_no_tex, backend_use_rc());
    if (check && !raw_check_snapshot(&g)) {
        check = 0;
        g.check_out = NULL;
    }
    batch.raw = &g;
    if (!s_backend->draw_raw(&surf, &batch)) {
        s_raw.declined[RAW_D_BACKEND]++;
        return 0;
    }
    if (check)
        raw_check(&g, &surf, check_buf);
    s_raw.ff_batches++;
    s_raw.ff_tris += tris;
    s_raw.ff_verts += hi - lo + 1;
    s_gpu.batches_ffp++;
    batch_note_state();
    s_gpu.tris_drawn += tris;
    note_drawn();
    if (t0) {
        s_prof.raw += xbox_HostNowNs() - t0;
        s_prof.raw_n++;
    }
    return 1;
}

/* One program input for a raw draw, by transform_vertex's rules: no array
 * (size 0) reads the attribute's current value; an array fetch_attr cannot
 * read is (0,0,0,1); an inline batch's arrays are in the buffered payload.
 * Returns 0 when the array is there but not all of min..max is readable --
 * fetch_attr would read some vertices and not others, so the batch stays
 * on the CPU. */
static int raw_vp_attrib(uint32_t a, uint32_t min, uint32_t max, Nv2aAttrib *out)
{
    const VertexAttr *va = &s_gpu.attr[a];

    memset(out, 0, sizeof *out);
    out->value[3] = 1.0f;
    if (!va->size) {
        memcpy(out->value, s_gpu.imm_attr[a], sizeof out->value);
        return 1;
    }
    if (!va->stride)
        return 1;
    switch (va->type) {
    case 0: case 1: case 2: case 4: case 5: case 6: break;
    default: return 1;                        /* fetch_attr: (0,0,0,1) */
    }
    if (s_gpu.inline_active) {
        size_t at = (size_t)va->offset + (size_t)min * va->stride;
        size_t bytes = (size_t)(max - min) * va->stride + attr_elem_bytes(va);
        if (at + bytes > (size_t)s_gpu.inline_count * 4)
            return 0;
        out->data = (const uint8_t *)s_gpu.inline_buf + at;
    } else {
        uint64_t at = (uint64_t)va->offset + (uint64_t)min * va->stride;
        uint32_t bytes = (max - min) * va->stride + attr_elem_bytes(va);
        if (!va->offset)
            return 1;
        if (!guest_span_ok(at, bytes))
            return 0;
        out->data = (const uint8_t *)xbox_GetMemoryOffset() + at;
        out->guest_va = (uint32_t)at;
    }
    out->type = va->type;
    out->size = va->size < 4 ? va->size : 4;
    out->stride = va->stride;
    out->bytes = (max - min) * va->stride + attr_elem_bytes(va);
    return 1;
}

/* Nv2aRawGeometry.extent for a program batch: its vertices transformed on
 * the CPU, as raster_batch_program would, for their extent only -- once per
 * batch (s_rext.done), and only when the back end asks. Vertices the CPU
 * path would clip away (w < 1e-3) are left out, and with them the points
 * clipping would add: the back end's tests (does it cover the surface?)
 * are coarse. For a screen-space batch the extent is exact. */
static struct {
    uint32_t done;                      /* the batch it was computed for */
    int ok;
    Nv2aRawExtent e;
} s_rext;
static uint32_t s_raw_serial;           /* bumped per program batch offered */

static int raw_extent(const Nv2aRawGeometry *g, Nv2aRawExtent *out)
{
    if (s_rext.done != s_raw_serial) {
        uint64_t t0 = prof_on() ? xbox_HostNowNs() : 0;
        uint32_t i, n = s_gpu.idx_count, span = g->max_index - g->min_index + 1;
        float su = 1.0f, sv = 1.0f;
        Nv2aRawExtent e = { 1e30f, -1e30f, 1e30f, -1e30f, 1e30f, -1e30f, 1e30f, -1e30f };
        int ok = n > 0;

        if (tex_size_from_format(s_gpu.texs[0].color)) {
            su = (float)s_gpu.texs[0].width;
            sv = (float)s_gpu.texs[0].height;
        }
        /* each vertex once: the range when the indices cover it, else them */
        for (i = 0; ok && i < (span <= n ? span : n); i++) {
            Nv2aVshOutput o;
            float u, v;
            if (!transform_vertex(span <= n ? g->min_index + i : s_gpu.idx[i], &o)) {
                ok = 0;
                break;
            }
            if (!(o.pos[3] >= 1e-3f))
                continue;                   /* clipped away (raster_xf_clipped) */
            u = o.tex[0][0] * su;
            v = o.tex[0][1] * sv;
            if (o.pos[0] < e.x0) e.x0 = o.pos[0];
            if (o.pos[0] > e.x1) e.x1 = o.pos[0];
            if (o.pos[1] < e.y0) e.y0 = o.pos[1];
            if (o.pos[1] > e.y1) e.y1 = o.pos[1];
            if (u < e.u0) e.u0 = u;
            if (u > e.u1) e.u1 = u;
            if (v < e.v0) e.v0 = v;
            if (v > e.v1) e.v1 = v;
        }
        s_rext.done = s_raw_serial;
        s_rext.ok = ok;
        s_rext.e = e;
        s_raw.ext_batches++;
        s_raw.ext_verts += span <= n ? span : n;
        if (t0) {
            s_prof.ext += xbox_HostNowNs() - t0;
            s_prof.ext_n++;
        }
    }
    *out = s_rext.e;
    return s_rext.ok;
}

/* A vertex-program batch offered to the back end untransformed (RECOMP_GPU_XF
 * vp or all): the program, its constants and the inputs. Returns 1 when it
 * has been drawn. */
static int try_draw_raw_vp(void)
{
    static uint16_t *ridx;
    static float *check_buf;
    static int check_n = -1;
    uint32_t i, lo, hi, prim, count, tris, start, len;
    uint64_t hash;
    static uint32_t check_every = 1000;
    Nv2aRawGeometry g;
    Nv2aSurface surf;
    Nv2aRenderState rs;
    Nv2aTexture tex, stex[4];
    Nv2aBatch batch;
    Nv2aVshOutput v0;
    const VertexAttr *tc;
    int check = 0;
    uint32_t capture_valid = 0;
    uint64_t t0 = prof_on() ? xbox_HostNowNs() : 0;

    if (!ridx && !(ridx = (uint16_t *)malloc((NV_MAX_INDICES / 4 * 6 + 8) * sizeof *ridx)))
        return 0;
    if (!nv2a_vsh_program_info(&start, &len, &hash) || nv2a_vsh_cxt_write()) {
        s_raw.declined[RAW_D_PROGRAM]++;
        return 0;
    }
    {
        int why = raw_indices(ridx, &prim, &count, &lo, &hi);
        if (why >= 0) {
            s_raw.declined[why]++;
            return 0;
        }
    }
    tris = prim == NV_PRIM_TRIANGLES ? count / 3 : count - 2;
    memset(&g, 0, sizeof g);
    for (i = 0; i < NV2A_VSH_INPUTS; i++)
        if (!raw_vp_attrib(i, lo, hi, &g.attr[i])) {
            s_raw.declined[RAW_D_SPAN]++;
            return 0;
        }
    /* The first vertex as the CPU path computes it: the back end's
     * screen-space (2D) decisions look at it. */
    uint64_t metadata_start = prof_on() ? xbox_HostNowNs() : 0;
    int metadata_ok = transform_vertex(s_gpu.idx[0], &v0);
    if (metadata_start) s_prof.metadata += xbox_HostNowNs() - metadata_start;
    if (!metadata_ok) {
        s_raw.declined[RAW_D_PROGRAM]++;
        return 0;
    }
    g.prim = prim;
    g.indices = ridx;
    g.index_count = count;
    g.min_index = lo;
    g.max_index = hi;
    g.kind = NV2A_RAW_PROGRAM;
    g.program = nv2a_vsh_program_words();
    g.program_start = start;
    g.program_len = len;
    g.program_hash = hash;
    g.constants = nv2a_vsh_constants();
    g.const_gen = nv2a_vsh_const_gen();
    g.w0 = v0.pos[3];
    g.d0 = pack_color(v0.d0);
    g.extent = raw_extent;
    s_raw_serial++;
    g.aa_sx = s_gpu.aa_sx;
    g.aa_sy = s_gpu.aa_sy;
    g.vp_off_z = nv2a_vsh_constant(59)[2];
    g.near_z = (uint32_t)clip_near_z();
    g.fog_enable = s_gpu.fog_enable;
    g.fog_mode = s_gpu.fog_mode;
    g.fog_param[0] = s_gpu.fog_param[0];
    g.fog_param[1] = s_gpu.fog_param[1];
    g.uv_scale0[0] = g.uv_scale0[1] = 1.0f;
    if (tex_size_from_format(s_gpu.texs[0].color)) {
        g.uv_scale0[0] = (float)s_gpu.texs[0].width;
        g.uv_scale0[1] = (float)s_gpu.texs[0].height;
    }
    if (check_n < 0) {
        /* RECOMP_GPU_XF_CHECK_EVERY: after the first n, every k-th program
         * batch (default 1000) */
        const char *e = getenv("RECOMP_GPU_XF_CHECK"), *k = getenv("RECOMP_GPU_XF_CHECK_EVERY");
        check_n = e ? atoi(e) : 0;
        check_every = k && atoi(k) > 0 ? (uint32_t)atoi(k) : 1000;
    }
    if (check_n > 0 && (s_raw.vp_batches < (uint32_t)check_n
                        || s_raw.vp_batches % check_every == 0)) {
        if (!check_buf)
            check_buf = (float *)malloc((size_t)65536 * NV2A_RAW_CHECK_FLOATS
                                        * sizeof *check_buf);
        if (check_buf) {
            g.check_out = check_buf;
            g.check_valid = &capture_valid;
            check = 1;
        }
    }
    /* No texture coordinates, no texture -- except that a screen-space
     * batch, or one whose first vertex is behind the eye, keeps its texture
     * as raster_batch_program keeps every program batch's (those were drawn
     * that way, on the CPU, until they moved here). */
    tc = texcoord_attr();
    s_xf_no_tex = g.w0 > 0.0f && g.w0 != 1.0f && !(tc->offset && tc->stride);
    backend_batch_init(&batch, &surf, &rs, &tex, stex, !s_xf_no_tex, backend_use_rc());
    if (check && !raw_check_snapshot(&g)) {
        check = 0;
        g.check_out = NULL;
    }
    batch.raw = &g;
    if (!s_backend->draw_raw(&surf, &batch)) {
        s_raw.declined[RAW_D_BACKEND]++;
        return 0;
    }
    if (check)
        raw_check(&g, &surf, check_buf);
    if (g.w0 == 1.0f)
        s_raw.vp2d_batches++;
    s_raw.vp_batches++;
    s_raw.vp_tris += tris;
    s_raw.vp_verts += hi - lo + 1;
    s_gpu.batches_program++;
    batch_note_state();
    s_gpu.tris_drawn += tris;
    note_drawn();
    if (t0) {
        s_prof.raw += xbox_HostNowNs() - t0;
        s_prof.raw_n++;
    }
    return 1;
}

/* RECOMP_EXEC_DRAW_DELAY_US=<us>: every batch costs the executor that much
 * more (a busy wait), to stand in on a fast machine for a slow one's
 * executor -- the Quest's runs two to three times slower -- and see its
 * frame pacing locally (RECOMP_FRAME_TRACE). */
static void exec_draw_delay(void)
{
    static long us = -1;
    uint64_t end;
    if (us < 0) {
        const char *e = getenv("RECOMP_EXEC_DRAW_DELAY_US");
        us = e ? atol(e) : 0;
    }
    if (us <= 0)
        return;
    end = xbox_HostNowNs() + (uint64_t)us * 1000ull;
    while (xbox_HostNowNs() < end)
        ;
}

static void raster_batch_program(void)
{
    exec_draw_delay();
    uint32_t i, n = s_gpu.idx_count;
    uint64_t t0, t1 = 0;

    if (!batch_uses_program() && raw_xf_enabled() && try_draw_raw())
        return;
    if (batch_uses_program() && raw_vp_enabled() && try_draw_raw_vp())
        return;
    if (!batch_uses_program())
        s_raw.cpu_batches++;
    else
        s_raw.vp_cpu_batches++;
    /* Points and lines: nothing below draws them (the switch at the end), so
     * nothing transforms them either -- VC3's E.S. mode has two such program
     * batches a frame, ~50 us each. A frame trace still sees them. */
    if (s_gpu.prim < NV_PRIM_TRIANGLES && s_ftrace != 2) {
        if (batch_uses_program()) {
            s_gpu.batches_program++;
            s_gpu.verts_program += n;
        } else {
            s_gpu.batches_ffp++;
        }
        batch_note_state();
        return;
    }
    t0 = prof_on() ? xbox_HostNowNs() : 0;

    if (!s_xf && !(s_xf = (Nv2aVshOutput *)calloc(NV_MAX_INDICES, sizeof *s_xf)))
        return;
    {
        /* All attributes/program/constants are fixed for this draw. Context
         * writes are an interpreter side effect and must execute per index. */
        static int reuse = -1;
        if (reuse < 0) {
            const char *value = getenv("RECOMP_VSH_VERTEX_CACHE");
            reuse = !value || !strcmp(value, "1");
        }
        uint32_t recent[256];
        int cached = reuse && batch_uses_program() && !nv2a_vsh_cxt_write();
        if (cached) memset(recent, 255, sizeof recent);
        for (i = 0; i < n; i++) {
            uint32_t index = s_gpu.idx[i], slot = index & 255u;
            if (cached && recent[slot] != UINT32_MAX && s_gpu.idx[recent[slot]] == index) {
                s_xf[i] = s_xf[recent[slot]];
            } else {
                if (!transform_vertex(index, &s_xf[i]))
                    return;                            /* no program loaded */
                if (cached) recent[slot] = i;
            }
        }
    }
    if (t0) {
        t1 = xbox_HostNowNs();
        if (batch_uses_program()) {
            s_prof.vp += t1 - t0;
            s_prof.vp_n++;
        } else {
            s_prof.ff += t1 - t0;
            s_prof.ff_n++;
        }
    }
    xf_set_viewport();
    {
        const VertexAttr *tc = texcoord_attr();
        s_xf_no_tex = !batch_uses_program() && !(tc->offset && tc->stride);
    }
    if (batch_uses_program()) {
        s_gpu.batches_program++;
        s_gpu.verts_program += n;
    } else {
        static int ftrace = -1;

        s_gpu.batches_ffp++;
        /* RECOMP_FFP_TRACE: the matrix and the first vertices of the first few
         * fixed-function batches, raw and transformed -- the one view that
         * tells a wrong matrix layout from wrong vertex data. */
        if (ftrace < 0)
            ftrace = getenv("RECOMP_FFP_TRACE") != NULL;
        if (ftrace && s_gpu.batches_ffp <= 4) {
            const float *m = s_gpu.composite;
            float in[4];

            fprintf(stderr, "  [FFP] batch %u prim %u n %u mode 0x%X"
                            " clip %ux%u+%u+%u aa %gx%g\n"
                            "  [FFP]   M = %g %g %g %g | %g %g %g %g |"
                            " %g %g %g %g | %g %g %g %g\n",
                    s_gpu.batches_ffp, s_gpu.prim, n, s_gpu.xf_mode,
                    s_gpu.clip_w, s_gpu.clip_h, s_gpu.clip_x, s_gpu.clip_y,
                    s_gpu.aa_sx, s_gpu.aa_sy,
                    m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7],
                    m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15]);
            for (i = 0; i < n && i < 4; i++) {
                fetch_attr(&s_gpu.attr[0], s_gpu.idx[i], in);
                fprintf(stderr, "  [FFP]   v%u (%g %g %g %g) -> (%g %g %g, w %g)\n",
                        s_gpu.idx[i], in[0], in[1], in[2], in[3],
                        s_xf[i].pos[0], s_xf[i].pos[1], s_xf[i].pos[2],
                        s_xf[i].pos[3]);
            }
        }
    }
    {
        /* RECOMP_VSH_TRACE=<n>: print n program batches -- attribute setup,
         * raw inputs, key constants, and what came out. */
        static int left = -1;
        if (left < 0) {
            const char *t = getenv("RECOMP_VSH_TRACE");
            left = t ? atoi(t) : 0;
        }
        /* Spread out: one every 20000 program batches, so a run that spends
         * its first half in menus still traces the 3D scene. */
        if (left > 0 && n >= 3 && s_gpu.batches_program % 20000 == 0) {
            float in[4];
            left--;
            fprintf(stderr, "[VTRACE] prim %u n %u idx %u %u %u\n", s_gpu.prim,
                    n, s_gpu.idx[0], s_gpu.idx[1], s_gpu.idx[2]);
            for (i = 0; i < NV_VERTEX_ATTRS; i++) {
                const VertexAttr *at = &s_gpu.attr[i];
                if (!at->size)
                    continue;
                fetch_attr(at, s_gpu.idx[0], in);
                fprintf(stderr, "[VTRACE]   v%u off %08X type %u size %u"
                        " stride %u = %g %g %g %g\n", i, at->offset, at->type,
                        at->size, at->stride, in[0], in[1], in[2], in[3]);
            }
            {
                static const uint32_t cs[] = {58, 59, 96, 97, 112, 113, 114, 115};
                for (i = 0; i < 8; i++) {
                    const float *c = nv2a_vsh_constant(cs[i]);
                    fprintf(stderr, "[VTRACE]   c[%u] %g %g %g %g%c", cs[i],
                            c[0], c[1], c[2], c[3], 10);
                }
            }
            for (i = 0; i < 3; i++)
                fprintf(stderr, "[VTRACE]   out%u pos %g %g %g %g\n", i,
                        s_xf[i].pos[0], s_xf[i].pos[1], s_xf[i].pos[2],
                        s_xf[i].pos[3]);
        }
    }
    batch_note_state();

    switch (s_gpu.prim) {
    case NV_PRIM_TRIANGLES:
        for (i = 0; i + 2 < n; i += 3)
            raster_xf_clipped(&s_xf[i], &s_xf[i+1], &s_xf[i+2]);
        break;
    case NV_PRIM_TRIANGLE_STRIP:
        /* every other triangle of a strip the other way round, as the GPU
         * (and GL) wind them: one facing for the whole strip, which culling
         * (the back end's) depends on */
        for (i = 0; i + 2 < n; i++)
            if (i & 1)
                raster_xf_clipped(&s_xf[i+1], &s_xf[i], &s_xf[i+2]);
            else
                raster_xf_clipped(&s_xf[i], &s_xf[i+1], &s_xf[i+2]);
        break;
    case NV_PRIM_TRIANGLE_FAN:
    case NV_PRIM_POLYGON:
        for (i = 1; i + 1 < n; i++)
            raster_xf_clipped(&s_xf[0], &s_xf[i], &s_xf[i+1]);
        break;
    case NV_PRIM_QUADS:
        for (i = 0; i + 3 < n; i += 4) {
            raster_xf_clipped(&s_xf[i], &s_xf[i+1], &s_xf[i+2]);
            raster_xf_clipped(&s_xf[i], &s_xf[i+2], &s_xf[i+3]);
        }
        break;
    case NV_PRIM_QUAD_STRIP:
        for (i = 0; i + 3 < n; i += 2) {
            raster_xf_clipped(&s_xf[i], &s_xf[i+1], &s_xf[i+3]);
            raster_xf_clipped(&s_xf[i], &s_xf[i+3], &s_xf[i+2]);
        }
        break;
    default:
        break;
    }
    /* The batch's triangles, all at once (see xf_queue_push). */
    xf_queue_flush();
    if (t0)
        s_prof.clip += xbox_HostNowNs() - t1;
    if (backend_draws())
        backend_flush(!s_xf_no_tex, backend_use_rc());
}

static void raster_batch(void)
{
    uint32_t i;
    uint32_t before = s_gpu.tris_drawn;
    int textured = 0;

    if (s_gpu.idx_count < 3)
        return;
    if (batch_uses_program() || batch_is_ffp()) {
        raster_batch_program();
        return;
    }
    if (!batch_is_screen_space()) {
        s_gpu.batches_untransformed++;
        return;
    }

    /* Count why, once per batch: the texture stage cannot change inside one. */
    {
        const VertexAttr *tc = texcoord_attr();

        if (!(tc->offset && tc->stride))
            s_gpu.batches_no_uv++;
        else if (!s_gpu.texs[0].valid)
            s_gpu.batches_no_tex++;
        else {
            s_gpu.batches_textured++;
            textured = 1;
            note_texture_use();
        }
    }

    switch (s_gpu.prim) {
    case NV_PRIM_TRIANGLES:
        for (i = 0; i + 2 < s_gpu.idx_count; i += 3)
            raster_indexed(s_gpu.idx[i], s_gpu.idx[i+1], s_gpu.idx[i+2],
                           vertex_color(s_gpu.idx[i]));
        break;
    case NV_PRIM_TRIANGLE_STRIP:     /* alternate triangles reversed, as above */
        for (i = 0; i + 2 < s_gpu.idx_count; i++)
            raster_indexed(s_gpu.idx[i + (i & 1)], s_gpu.idx[i + 1 - (i & 1)], s_gpu.idx[i+2],
                           vertex_color(s_gpu.idx[i]));
        break;
    case NV_PRIM_TRIANGLE_FAN:
    case NV_PRIM_POLYGON:
        for (i = 1; i + 1 < s_gpu.idx_count; i++)
            raster_indexed(s_gpu.idx[0], s_gpu.idx[i], s_gpu.idx[i+1],
                           vertex_color(s_gpu.idx[0]));
        break;
    case NV_PRIM_QUADS:
        /* Independent quads, four vertices each. A batch of eight is two
         * quads, not one six-triangle fan around the first vertex; with
         * exactly four the two agreed, which is why sharing the fan arm
         * looked right. */
        for (i = 0; i + 3 < s_gpu.idx_count; i += 4) {
            raster_indexed(s_gpu.idx[i], s_gpu.idx[i+1], s_gpu.idx[i+2],
                           vertex_color(s_gpu.idx[i]));
            raster_indexed(s_gpu.idx[i], s_gpu.idx[i+2], s_gpu.idx[i+3],
                           vertex_color(s_gpu.idx[i]));
        }
        break;
    case NV_PRIM_QUAD_STRIP:
        /* Each vertex pair past the first closes another quad against the
         * pair before it. */
        for (i = 0; i + 3 < s_gpu.idx_count; i += 2) {
            raster_indexed(s_gpu.idx[i], s_gpu.idx[i+1], s_gpu.idx[i+3],
                           vertex_color(s_gpu.idx[i]));
            raster_indexed(s_gpu.idx[i], s_gpu.idx[i+3], s_gpu.idx[i+2],
                           vertex_color(s_gpu.idx[i]));
        }
        break;
    default:
        break;                             /* points and lines: not yet */
    }
    if (backend_draws())
        backend_flush(textured, 0);

    if (s_gpu.tris_drawn && (s_gpu.tris_drawn % 500) == 0)
        fprintf(stderr, "  [GPU] %u triangles rasterised\n", s_gpu.tris_drawn);

    /* Capture the surface while the geometry is still on it.
     *
     * The periodic report dumps too, but a title clears every frame and draws
     * in only some of them, so a report almost always lands on a surface that
     * was wiped a moment ago -- which reads as "nothing was drawn" when the
     * triangles went down correctly just before it. A few frames that actually
     * contain geometry are worth more than any number of clears. */
    if (s_gpu.tris_drawn != before && s_drawn_dumps < FB_DUMP_AFTER_DRAW
        && !s_flip_dumping) {
        s_drawn_dumps++;
        dump_surface_bmp();
    }
}

/* What a batch actually contains. Before anything can be rasterised, the
 * question is what space attribute 0 arrives in: a title running a vertex
 * program hands over object-space positions that mean nothing without running
 * it, while pre-transformed screen-space coordinates can be drawn directly. */
/* RECOMP_FRAME_TRACE=<flag file>: once the file exists, log every batch of
 * the next whole frame (flip to flip) -- where it drew, with what texture,
 * blend and depth state, and how many pixels it actually wrote. "The frame
 * is black" has many causes and this is what tells them apart. */

static void frame_trace_flip(void)
{
    static const char *flag = (const char *)-1;
    if (flag == (const char *)-1)
        flag = getenv("RECOMP_FRAME_TRACE");
    if (!flag)
        return;
    if (s_ftrace == 3) {
        /* Deleting the flag file re-arms the trace for the next time it
         * appears, so one run can trace several moments. */
        FILE *f = fopen(flag, "rb");
        if (f)
            fclose(f);
        else
            s_ftrace = 0;
        return;
    }
    if (s_ftrace == 2) {
        s_ftrace = 3;
        fprintf(stderr, "[FTRACE] end of frame\n");
        return;
    }
    if (s_ftrace == 0) {
        FILE *f = fopen(flag, "rb");
        if (!f)
            return;
        fclose(f);
        s_ftrace = 2;
        fprintf(stderr, "[FTRACE] frame begins (flip %u)\n", s_gpu.flips);
    }
}

static void draw_primitive(void)
{
    float v[4];
    uint32_t i;

    if (!s_gpu.prim || !s_gpu.idx_count)
        return;
    s_gpu.draws++;
    /* (every 200 draws was 300 lines a second in a 3D scene, 2% of the
     * executor; RECOMP_PB_EXEC_VERBOSE keeps that) */
    {
        static int every = -1;
        if (every < 0)
            every = getenv("RECOMP_PB_EXEC_VERBOSE") ? 200 : 100000;
        if ((s_gpu.draws % (uint32_t)every) == 0)
            fprintf(stderr, "  [GPU] draw #%u\n", s_gpu.draws);
    }
    s_gpu.verts += s_gpu.idx_count;

    /* How many batches carry coordinates at all, and what range they span.
     * A pipeline that decodes perfectly and draws nothing is indistinguishable
     * from one that never ran, unless the vertices themselves are measured. */
    {
        float p[4];
        if (fetch_attr(&s_gpu.attr[0], s_gpu.idx[0], p)) {
            if (p[0] != 0.0f || p[1] != 0.0f || p[2] != 0.0f) {
                s_gpu.nonzero_draws++;
                if (p[0] < s_gpu.min_x) s_gpu.min_x = p[0];
                if (p[0] > s_gpu.max_x) s_gpu.max_x = p[0];
                if (p[1] < s_gpu.min_y) s_gpu.min_y = p[1];
                if (p[1] > s_gpu.max_y) s_gpu.max_y = p[1];
            }
        }
    }

    {
        uint32_t t0 = s_gpu.tris_drawn;
        uint64_t p0 = s_gpu.pixels;
        uint64_t b0 = prof_on() ? xbox_HostNowNs() : 0;
        raster_batch();
        if (b0)
            s_prof.batch += xbox_HostNowNs() - b0;
        if (s_ftrace == 2) {
            fprintf(stderr, "[FTRACE] %s prim %u n %u surf %08X %ux%u+%u+%u"
                    " pitch %u | tex %s %08X %ux%u fmt %02X | blend %u %X/%X"
                    " eq %X | z test %u func %X mask %u | tris %u px %llu\n",
                    (s_gpu.xf_mode & 3) == 2 ? "PRG" : "FIX", s_gpu.prim,
                    s_gpu.idx_count, s_gpu.color_offset, s_gpu.clip_w,
                    s_gpu.clip_h, s_gpu.clip_x, s_gpu.clip_y, s_gpu.pitch,
                    s_gpu.texs[0].valid ? "on" : "off", s_gpu.texs[0].offset,
                    s_gpu.texs[0].width, s_gpu.texs[0].height, s_gpu.texs[0].color,
                    s_gpu.blend_enable, s_gpu.blend_sfactor,
                    s_gpu.blend_dfactor, s_gpu.blend_equation,
                    s_gpu.depth_test, s_gpu.depth_func, s_gpu.depth_mask,
                    s_gpu.tris_drawn - t0,
                    (unsigned long long)(s_gpu.pixels - p0));
            if ((s_gpu.xf_mode & 3) == 2 && s_xf)
                fprintf(stderr, "[FTRACE]     v0 %g %g %g %g  v1 %g %g  v2 %g %g%c",
                        s_xf[0].pos[0], s_xf[0].pos[1], s_xf[0].pos[2],
                        s_xf[0].pos[3], s_xf[1].pos[0], s_xf[1].pos[1],
                        s_xf[2].pos[0], s_xf[2].pos[1], 10);
            if (s_gpu.rc_seen) {
                int st;
                fprintf(stderr, "[FTRACE]     rc stages %u ctl %08X prog %05X fin %08X %08X",
                        s_gpu.rc.control & 0xFF, s_gpu.rc.control,
                        s_gpu.rc.stage_program, s_gpu.rc.final0, s_gpu.rc.final1);
                for (st = 0; st < 4; st++)
                    if ((s_gpu.rc.stage_program >> (st * 5)) & 0x1F)
                        fprintf(stderr, " | t%d %08X %ux%u fmt %02X%s", st,
                                s_gpu.texs[st].offset, s_gpu.texs[st].width,
                                s_gpu.texs[st].height, s_gpu.texs[st].color,
                                s_gpu.texs[st].valid ? "" : " (invalid)");
                fputc(10, stderr);
                for (st = 0; st < (int)(s_gpu.rc.control & 0xFF) && st < 8; st++)
                    fprintf(stderr, "[FTRACE]       s%d icw %08X %08X ocw %08X %08X c %08X %08X%c",
                            st, s_gpu.rc.color_icw[st], s_gpu.rc.alpha_icw[st],
                            s_gpu.rc.color_ocw[st], s_gpu.rc.alpha_ocw[st],
                            s_gpu.rc.factor0[st], s_gpu.rc.factor1[st], 10);
            }
            if ((s_gpu.xf_mode & 3) == 2) {
                uint32_t r;
                for (r = 112; r < 116; r++) {
                    const float *c = nv2a_vsh_constant(r);
                    fprintf(stderr, "[FTRACE]     c[%u] %g %g %g %g%c", r,
                            c[0], c[1], c[2], c[3], 10);
                }
            }
        }
    }

    static int prim_verbose = -1;   /* cached: this runs for every draw */
    if (prim_verbose < 0)
        prim_verbose = getenv("RECOMP_PB_EXEC_VERBOSE") != NULL;
    if (prim_verbose) {
        static int shown;
        if (shown++ < 6) {
            fprintf(stderr, "  [GPU] prim %u, %u indices, pos attr:"
                            " off 0x%08X type %u size %u stride %u\n",
                    s_gpu.prim, s_gpu.idx_count, s_gpu.attr[0].offset,
                    s_gpu.attr[0].type, s_gpu.attr[0].size, s_gpu.attr[0].stride);
            /* The texture stage, for either kind of batch. This used to print
             * only for inline batches, which meant a title drawing through
             * vertex arrays -- Half-Life 2's menu, for one -- showed no
             * texture state at all, and the reason a quad sampled flat was
             * invisible. */
            fprintf(stderr, "  [GPU]   tex: off 0x%08X %ux%u pitch %u"
                            " colour 0x%02X swizzled %d valid %d\n",
                    s_gpu.texs[0].offset, s_gpu.texs[0].width, s_gpu.texs[0].height,
                    s_gpu.texs[0].pitch, s_gpu.texs[0].color,
                    d3d8_format_is_swizzled(s_gpu.texs[0].color), s_gpu.texs[0].valid);
            {
                uint32_t k;
                for (k = 0; k < s_gpu.idx_count && k < 3; k++) {
                    float t[2];
                    if (fetch_texcoord(s_gpu.idx[k], t))
                        fprintf(stderr, "  [GPU]   uv[%u] = %.3f %.3f\n",
                                k, t[0], t[1]);
                }
            }
            /* An inline batch has no guest buffer to go and look at -- the
             * vertices are the payload -- so print the payload too. */
            if (s_gpu.inline_active) {
                uint32_t k;
                fprintf(stderr, "  [GPU]   inline %u dwords:", s_gpu.inline_count);
                for (k = 0; k < s_gpu.inline_count && k < 16; k++)
                    fprintf(stderr, " %08X", s_gpu.inline_buf[k]);
                fprintf(stderr, "\n");
                for (k = 0; k < s_gpu.idx_count && k < 4; k++) {
                    float t[2];
                    if (fetch_texcoord(s_gpu.idx[k], t))
                        fprintf(stderr, "  [GPU]   uv[%u] = %.3f %.3f\n",
                                k, t[0], t[1]);
                }
                fprintf(stderr, "  [GPU]   tex: off 0x%08X %ux%u pitch %u"
                                " colour 0x%02X valid %d\n",
                        s_gpu.texs[0].offset, s_gpu.texs[0].width, s_gpu.texs[0].height,
                        s_gpu.texs[0].pitch, s_gpu.texs[0].color, s_gpu.texs[0].valid);
            }
            {
                /* Every attribute the batch has, not just position. If the
                 * other streams carry data and position does not, the problem
                 * is one buffer rather than the whole vertex path. */
                const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
                uint32_t a, k;
                for (a = 0; a < NV_VERTEX_ATTRS; a++) {
                    const VertexAttr *at = &s_gpu.attr[a];
                    uint32_t nz = 0;
                    if (!at->offset || !at->size)
                        continue;
                    for (k = 0; k < 64; k++)
                        if (mem[at->offset + k]) nz++;
                    fprintf(stderr, "  [GPU]   attr%-2u off 0x%08X type %u"
                                    " size %u stride %-3u  %u/64 bytes set\n",
                            a, at->offset, at->type, at->size, at->stride, nz);
                }
            }
            {
                /* Raw bytes at the array, in case the values read as zero:
                 * that looks the same whether the offset is wrong or the
                 * buffer genuinely has not been filled yet. */
                const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
                uint32_t k;
                fprintf(stderr, "  [GPU]   bytes @0x%08X:", s_gpu.attr[0].offset);
                for (k = 0; k < 32; k++)
                    fprintf(stderr, " %02X", mem[s_gpu.attr[0].offset + k]);
                fprintf(stderr, "\n");
                fprintf(stderr, "  [GPU]   indices:");
                for (k = 0; k < s_gpu.idx_count && k < 8; k++)
                    fprintf(stderr, " %u", s_gpu.idx[k]);
                fprintf(stderr, "\n");
            }
            for (i = 0; i < s_gpu.idx_count && i < 3; i++) {
                if (fetch_attr(&s_gpu.attr[0], s_gpu.idx[i], v))
                    fprintf(stderr, "  [GPU]   v[%u] = %.3f %.3f %.3f %.3f\n",
                            s_gpu.idx[i], v[0], v[1], v[2], v[3]);
            }
        }
    }
}

/* Draw the vertices the title wrote straight into the pushbuffer.
 *
 * INLINE_ARRAY carries no offsets and no indices: the dwords between BEGIN and
 * END *are* the vertex buffer, packed in attribute order using the same
 * SET_VERTEX_DATA_ARRAY_FORMAT registers an ordinary array would use. So the
 * whole batch is describable as a vertex array whose base happens to be that
 * payload, which means synthesising the layout and handing it to the existing
 * path -- rather than a second copy of the topology and rasterisation code.
 *
 * The title's own attribute table is saved and put back: these offsets and
 * strides are ours, and it has not stopped using its.
 *
 * ponytail: each attribute is padded to a whole dword. That is exact for the
 * float and D3DCOLOR formats every inline batch actually uses; a packed
 * sub-dword attribute would need the unpadded layout.
 */
static void draw_inline_array(void)
{
    VertexAttr saved[NV_VERTEX_ATTRS];
    uint32_t off = 0, a, i, vsize, count;

    memcpy(saved, s_gpu.attr, sizeof saved);

    for (a = 0; a < NV_VERTEX_ATTRS; a++) {
        uint32_t bytes;
        if (!s_gpu.attr[a].size)
            continue;
        switch (s_gpu.attr[a].type) {
        case 0:  bytes = 4;                        break;  /* D3DCOLOR   */
        case 2:  bytes = 4 * s_gpu.attr[a].size;   break;  /* float      */
        case 4:  bytes = s_gpu.attr[a].size;       break;  /* ubyte norm */
        default: bytes = 4 * s_gpu.attr[a].size;   break;
        }
        s_gpu.attr[a].offset = off;
        off += (bytes + 3u) & ~3u;
    }
    vsize = off;
    if (!vsize)
        goto out;

    count = (s_gpu.inline_count * 4) / vsize;
    if (count < 3 || count > NV_MAX_INDICES)
        goto out;
    for (a = 0; a < NV_VERTEX_ATTRS; a++)
        if (s_gpu.attr[a].size)
            s_gpu.attr[a].stride = vsize;

    for (i = 0; i < count; i++)
        s_gpu.idx[i] = i;
    s_gpu.idx_count = count;

    s_gpu.inline_active = 1;
    draw_primitive();
    s_gpu.inline_active = 0;

out:
    memcpy(s_gpu.attr, saved, sizeof saved);
    s_gpu.idx_count = 0;
}

/* Draw the vertices SET_VERTEX3F/4F completed.
 *
 * Same trick as draw_inline_array: rather than a second copy of the topology
 * and rasterisation code, describe what was accumulated as an ordinary vertex
 * array and hand it to the existing path. The layout is ours and fixed, so
 * the attribute table is written out here rather than derived from the
 * title's format registers.
 *
 * The title's own table is saved and put back -- it has not stopped using it.
 *
 * ponytail: position, diffuse and texcoord0 only. That is what a 2D quad
 * carries and what this rasteriser samples; a second texcoord set or a normal
 * would need the D3D11 translator, not more slots here.
 */
static void draw_immediate(void)
{
    VertexAttr saved[NV_VERTEX_ATTRS];
    uint32_t i;

    if (s_gpu.imm_count < 3)
        return;

    memcpy(saved, s_gpu.attr, sizeof saved);
    memset(s_gpu.attr, 0, sizeof s_gpu.attr);
    /* Offsets are byte offsets into inline_buf here, not guest addresses --
     * fetch_attr reads them that way while inline_active is set, which is
     * also why 0 is a legal offset for position. Every attribute is a float4;
     * the ones the batch never set carry their standing values, as on the
     * GPU. */
    for (i = 0; i < NV_VERTEX_ATTRS; i++) {
        s_gpu.attr[i].type = 2;
        s_gpu.attr[i].size = 4;
        s_gpu.attr[i].offset = i * 16;
        s_gpu.attr[i].stride = IMM_VERTEX_DWORDS * 4;
    }

    for (i = 0; i < s_gpu.imm_count && i < NV_MAX_INDICES; i++)
        s_gpu.idx[i] = i;
    s_gpu.idx_count = i;

    /* fetch_attr bounds-checks against inline_count dwords. */
    s_gpu.inline_count = s_gpu.imm_count * IMM_VERTEX_DWORDS;
    s_gpu.inline_active = 1;
    draw_primitive();
    s_gpu.inline_active = 0;

    memcpy(s_gpu.attr, saved, sizeof saved);
    s_gpu.idx_count = 0;
    s_gpu.inline_count = 0;
}

/* A vertex is complete: append all 16 attributes in the layout
 * draw_immediate describes. */
static void imm_emit_vertex(void)
{
    uint32_t at = s_gpu.imm_count * IMM_VERTEX_DWORDS;

    if (!s_gpu.prim || at + IMM_VERTEX_DWORDS > NV_MAX_INLINE)
        return;
    memcpy(&s_gpu.inline_buf[at], s_gpu.imm_attr, sizeof s_gpu.imm_attr);
    s_gpu.imm_count++;
}

/* The immediate-mode writes. Returns 1 if `method` was one of them.
 *
 * Split out because it is a range test against five separate bases, and that
 * reads better than five more cases in an already long switch.
 */
/* The immediate-mode attribute methods (xemu pgraph.c SET_VERTEX_DATA*).
 * Each sets an attribute's current value; completing attribute 0 -- the
 * position -- emits a vertex carrying every attribute as it stands. This used
 * to keep position, diffuse and texcoord 0 only, which dropped any quad with
 * a second texture coordinate: Burnout 3 composites its whole 3D scene into
 * the frame with exactly such a quad, and the frame never got the scene. */
static int imm_vertex_method(uint32_t method, uint32_t param)
{
    union { uint32_t u; float f; } v;
    uint32_t attr, c;
    float *a;
    v.u = param;

    if (method >= NV097_SET_VERTEX4F && method < NV097_SET_VERTEX4F + 16) {
        c = (method - NV097_SET_VERTEX4F) / 4;
        s_gpu.imm_attr[0][c] = v.f;
        s_gpu.imm_used |= 1;
        if (c == 3)
            imm_emit_vertex();
        return 1;
    }
    if (method >= NV097_SET_VERTEX3F && method < NV097_SET_VERTEX3F + 12) {
        c = (method - NV097_SET_VERTEX3F) / 4;
        s_gpu.imm_attr[0][c] = v.f;
        s_gpu.imm_used |= 1;
        if (c == 2) {
            s_gpu.imm_attr[0][3] = 1.0f;
            imm_emit_vertex();
        }
        return 1;
    }
    if (method >= NV097_SET_VERTEX_DATA2F_M
            && method < NV097_SET_VERTEX_DATA2F_M + NV_VERTEX_ATTRS * 8) {
        attr = (method - NV097_SET_VERTEX_DATA2F_M) / 8;
        c = ((method - NV097_SET_VERTEX_DATA2F_M) % 8) / 4;
        a = s_gpu.imm_attr[attr];
        a[c] = v.f;
        if (c == 1) {
            a[2] = 0.0f; a[3] = 1.0f;
        }
        s_gpu.imm_used |= (uint16_t)(1u << attr);
        if (attr == 0 && c == 1)
            imm_emit_vertex();
        return 1;
    }
    if (method >= NV097_SET_VERTEX_DATA4F_M
            && method < NV097_SET_VERTEX_DATA4F_M + NV_VERTEX_ATTRS * 16) {
        attr = (method - NV097_SET_VERTEX_DATA4F_M) / 16;
        c = ((method - NV097_SET_VERTEX_DATA4F_M) % 16) / 4;
        s_gpu.imm_attr[attr][c] = v.f;
        s_gpu.imm_used |= (uint16_t)(1u << attr);
        if (attr == 0 && c == 3)
            imm_emit_vertex();
        return 1;
    }
    if (method >= NV097_SET_VERTEX_DATA2S
            && method < NV097_SET_VERTEX_DATA2S + NV_VERTEX_ATTRS * 4) {
        attr = (method - NV097_SET_VERTEX_DATA2S) / 4;
        a = s_gpu.imm_attr[attr];
        a[0] = (float)(int16_t)(param & 0xFFFF);
        a[1] = (float)(int16_t)(param >> 16);
        a[2] = 0.0f; a[3] = 1.0f;
        s_gpu.imm_used |= (uint16_t)(1u << attr);
        if (attr == 0)
            imm_emit_vertex();
        return 1;
    }
    if (method >= NV097_SET_VERTEX_DATA4UB
            && method < NV097_SET_VERTEX_DATA4UB + NV_VERTEX_ATTRS * 4) {
        /* Bytes in register order, x from the low byte (xemu). */
        attr = (method - NV097_SET_VERTEX_DATA4UB) / 4;
        a = s_gpu.imm_attr[attr];
        a[0] = (float)( param        & 0xFF) / 255.0f;
        a[1] = (float)((param >>  8) & 0xFF) / 255.0f;
        a[2] = (float)((param >> 16) & 0xFF) / 255.0f;
        a[3] = (float)( param >> 24        ) / 255.0f;
        s_gpu.imm_used |= (uint16_t)(1u << attr);
        if (attr == 0)
            imm_emit_vertex();
        return 1;
    }
    if (method >= NV097_SET_VERTEX_DATA4S_M
            && method < NV097_SET_VERTEX_DATA4S_M + NV_VERTEX_ATTRS * 8) {
        attr = (method - NV097_SET_VERTEX_DATA4S_M) / 8;
        c = ((method - NV097_SET_VERTEX_DATA4S_M) % 8) / 4;
        a = s_gpu.imm_attr[attr];
        a[c * 2]     = (float)(int16_t)(param & 0xFFFF);
        a[c * 2 + 1] = (float)(int16_t)(param >> 16);
        s_gpu.imm_used |= (uint16_t)(1u << attr);
        if (attr == 0 && c == 1)
            imm_emit_vertex();
        return 1;
    }
    return 0;
}
/* The texture stage registers, all four stages. Stage i's registers are
 * 0x1B00 + 0x40*i onwards; only stage 0 used to be decoded, which was
 * enough for menus drawn one texture at a time and not for a 3D frame that
 * composites its scene through a second stage. */
static void tex_stage_method(uint32_t method, uint32_t param)
{
    uint32_t stage = (method - NV_TEX_FIRST) / 0x40;
    uint32_t reg = NV_TEX_FIRST + ((method - NV_TEX_FIRST) & 0x3F);
    Texture *t = &s_gpu.texs[stage];

    switch (reg) {
    case NV097_SET_TEXTURE_OFFSET:
        /* A DMA-object offset like a surface's: physical, reached through
         * the contiguous window when it names contiguous memory. */
        t->offset = dma_resolve(param);
        break;
    case NV097_SET_TEXTURE_FORMAT:
        t->color = (param >> 8) & 0xFF;
        t->cube = (param >> 2) & 1;
        t->border_color = (param >> 3) & 1;    /* BORDER_SOURCE: colour */
        t->levels = (param >> 16) & 0xF;
        /* A swizzled texture carries its own dimensions here, as log2 in
         * BASE_SIZE_U/V. It has to: IMAGE_RECT describes a linear image, and
         * a title that only uses swizzled textures never sends one. */
        if (tex_size_from_format(t->color)) {
            t->width  = 1u << ((param >> 20) & 0xF);
            t->height = 1u << ((param >> 24) & 0xF);
        }
        break;
    case NV097_SET_TEXTURE_PALETTE:
        /* The low six bits carry the DMA context and the entry count. */
        t->palette = dma_resolve(param & ~0x3Fu);
        break;
    case NV097_SET_TEXTURE_ADDRESS:
        /* Four bits per axis: 1 wrap, 2 mirror, 3 clamp-to-edge, 4 border
         * (the border colour when FORMAT selects it, else clamped). */
        t->addr_u =  param        & 0xF;
        t->addr_v = (param >>  8) & 0xF;
        break;
    case NV097_SET_TEXTURE_CONTROL1:
        t->pitch = param >> 16;          /* linear formats only */
        break;
    case NV097_SET_TEXTURE_IMAGE_RECT:
        t->width  = param >> 16;
        t->height = param & 0xFFFF;
        break;
    case 0x1B14:                                  /* SET_TEXTURE_FILTER */
        t->filter = param;
        break;
    case 0x1B24:                                  /* SET_TEXTURE_BORDER_COLOR */
        t->border = param;
        break;
    default:
        break;
    }
    tex_update_valid(t);
    if (stage == 0)
        record_tex_reg(method, param);
}

/* The flip hold (nv2a_flip_hold.h). The executor arms it at FLIP_STALL; the
 * ack loop in xbox_memory_layout.c polls it each pass and, while it holds,
 * walks nothing, leaves DMA_GET behind PUT and the PFB flush unacknowledged.
 * Both run on the ack thread, so the state needs no lock. */
static XboxFlipHold s_flip_hold;
static uint32_t s_vbl_count;        /* the vblank count last seen to move */
static uint64_t s_vbl_moved_ns;
/* The vblank count when the walk that reaches a FLIP_STALL began, which is
 * close to when the title submitted the segment holding its Swap. Sampled
 * at the FLIP_STALL instead, the segment's own draw time (several ms) moved
 * a frame the title swapped just before a vblank past it; the title's next
 * frame then counted as a second flip in the same vblank and was held for
 * most of a frame. */
static uint32_t s_walk_vbl;

static uint64_t s_walk_ns;          /* when that walk began */

void nv2a_pb_exec_walk_begin(void)
{
    s_walk_vbl = xbox_VblankCount();
    s_walk_ns = xbox_HostNowNs();
}

/* RECOMP_FRAME_TRACE=1: where a frame that missed its vblank lost the time.
 * For every flip: the guest vblanks since the previous flip (1 on time, 2+
 * a missed one), how long after the latest vblank the walk carrying it
 * began (the title's side: when its last segment arrived) and how long the
 * walk took to reach the flip (the executor's side). Once a second, the
 * averages for on-time and for late flips:
 *   [FRAMES] 49 flips, 10 late | on time: arrived 6.1 ms after the vblank,
 *            executed in 2.3 | late: arrived 14.9, executed in 3.0
 * A late flip that arrived late is the title's (or its waits'); one that
 * arrived early and executed long is the executor's. */
static void frame_trace(uint64_t flip_ns)
{
    static int on = -1;
    static uint32_t last_vbl, n, late;
    static double arr[2], exe[2];
    static uint32_t cnt[2];
    static uint64_t t0;
    uint32_t vbl, dv;
    uint64_t vns;
    int k;

    if (on < 0)
        on = getenv("RECOMP_FRAME_TRACE") != NULL;
    if (!on)
        return;
    vbl = xbox_VblankCount();
    vns = xbox_VblankLastNs();
    dv = last_vbl ? vbl - last_vbl : 1;
    last_vbl = vbl;
    k = dv >= 2;
    n++;
    late += k;
    cnt[k]++;
    /* the walk's start against the vblank before it (the walk may have
     * begun before the latest one: then against the one before that) */
    arr[k] += s_walk_ns >= vns ? (s_walk_ns - vns) / 1e6 : -((vns - s_walk_ns) / 1e6);
    exe[k] += (flip_ns - s_walk_ns) / 1e6;
    if (!t0)
        t0 = flip_ns;
    if (flip_ns - t0 >= 1000000000ull) {
        fprintf(stderr, "[FRAMES] %u flips, %u late | on time: arrived %.1f ms after the"
                " vblank, executed in %.1f | late: arrived %.1f, executed in %.1f\n",
                n, late, cnt[0] ? arr[0] / cnt[0] : 0.0, cnt[0] ? exe[0] / cnt[0] : 0.0,
                cnt[1] ? arr[1] / cnt[1] : 0.0, cnt[1] ? exe[1] / cnt[1] : 0.0);
        n = late = 0;
        arr[0] = arr[1] = exe[0] = exe[1] = 0;
        cnt[0] = cnt[1] = 0;
        t0 = flip_ns;
    }
}

/* RECOMP_FLIP_PACING: unset or 0 off (flips complete at once and frame
 * counters are bumped on every flip, as before), edge (D3D's rule: a late
 * frame waits for the next vblank), anything else on. Opt-in: it holds the
 * title's GPU on the guest vblank clock, which only runs under RECOMP_VBLANK,
 * and a held flip is a stall a title's own pacing has never seen here.
 * The first caller can be the timer thread, a KeSetTimer caller (through
 * the vblank mode) or the ack thread. Two first callers read the same
 * variable and store the same values, the edge flag before the mode, so the
 * race costs at most a second log line. No Interlocked: tests link the
 * executor without the platform layer (tests/nv2a_ffp_backend). */
int nv2a_pb_exec_flip_pacing(void)
{
    static volatile int mode = -1;
    if (mode < 0) {
        const char *e = getenv("RECOMP_FLIP_PACING");
        int m = (!e || !*e || !strcmp(e, "0")) ? 0
                : !strcmp(e, "edge") ? 2 : 1;
        s_flip_hold.edge = m == 2;
        mode = m;
        if (e)
            fprintf(stderr, "  [GPU] flip pacing %s (RECOMP_FLIP_PACING=%s)\n",
                    m == 0 ? "off" : m == 2 ? "edge" : "on", e);
    }
    return mode;
}

/* The last swap's presentation interval in vblanks (D3D's 1, 2, 3; 0 for
 * IMMEDIATE), recorded only under flip pacing; 0 before any swap. A host
 * showing more frames than the title makes (an interpolator) reads it. */
uint32_t nv2a_pb_exec_swap_interval(void)
{
    return s_flip_hold.swap_interval;
}

/* The last semaphore release (BACK_END_WRITE_SEMAPHORE_RELEASE's value, a
 * D3D fence's time) the decode has passed, in push-buffer order: a backend
 * drawing can tell where in the title's stream it is. The semaphore itself
 * is written later, once the draws before it are submitted (deferred
 * writes), so it trails the decode; a deferred back end's draws run after
 * the decode has gone on, so each carries its own (Nv2aRenderState.release).
 * 0 before any. */
uint32_t nv2a_pb_exec_release_decoded(void)
{
    return __atomic_load_n(&s_release_decoded, __ATOMIC_RELAXED);
}

/* The guest vblank count, and whether it is a running clock: vblanks are on
 * and the count moved within XBOX_FLIP_CLOCK_STALE_NS. Without it a hold
 * would only ever end on its timeout. */
static uint32_t flip_clock(uint64_t now_ns, int *ok)
{
    uint32_t c = xbox_VblankCount();
    if (c != s_vbl_count) {
        s_vbl_count = c;
        s_vbl_moved_ns = now_ns;
    }
    *ok = s_vbl_moved_ns && now_ns - s_vbl_moved_ns < XBOX_FLIP_CLOCK_STALE_NS;
    return c;
}

/* Whether a flip is held right now, for a thread other than the ack loop's
 * (the flush acknowledger): a read of one int, stale by at most a pass. */
int nv2a_pb_exec_flip_is_held(void)
{
    return s_flip_hold.held;
}

/* Once per pass of the ack loop: 1 while a flip is held. */
int nv2a_pb_exec_flip_poll(void)
{
    uint64_t now;
    uint32_t c;
    int ok;

    if (!s_flip_hold.held)
        return 0;
    now = xbox_HostNowNs();
    c = flip_clock(now, &ok);
    return xbox_FlipHoldPoll(&s_flip_hold, c, now, ok);
}

/* The hold's line in the periodic [GPU] report, then reset. */
static void flip_hold_report(void)
{
    XboxFlipHold *h = &s_flip_hold;
    if (nv2a_pb_exec_flip_pacing() == 0)
        return;
    fprintf(stderr, "[GPU] flip hold: holds %u held_ms %.1f hold_timeouts %u"
            " clock_stops %u iv0 %u iv1 %u iv2 %u iv3 %u nonop %u"
            " counters_owned %u\n", h->holds, h->held_ns / 1e6, h->timeouts,
            h->clock_stops, h->iv[0], h->iv[1], h->iv[2], h->iv[3], h->nonop,
            xbox_Nv2aFrameCountersOwned());
    h->holds = h->timeouts = h->clock_stops = h->nonop = 0;
    h->iv[0] = h->iv[1] = h->iv[2] = h->iv[3] = 0;
    h->held_ns = 0;
}

/* A run of parameter words to one non-incrementing method, from the walker
 * (nv2a_pb_scan.c): index lists and inline vertex data, which came a call
 * per word -- some two hundred thousand a frame in a busy scene, each
 * through every check below. Takes the whole run when it is plain data for
 * an open primitive, exactly as the per-word cases do, and returns 1;
 * otherwise takes nothing and returns 0, and the walker goes word by word. */
void nv2a_pb_exec_method(uint32_t subch, uint32_t method, uint32_t param);

/* ── The state methods' dispatch ──────────────────────────────────────────
 * A method that no case of nv2a_pb_exec_method's switch takes went through a
 * chain of range checks -- combiner registers, the transform context in the
 * constant file, program and constant uploads, texture registers, vertex
 * array offsets and formats -- a dozen or more compares for most words of
 * every frame. chain_kind is that chain, its conditions in their order,
 * returning which branch it took and the register index within the range;
 * dispatch_kind answers the same from a table built from it once.
 * RECOMP_PB_DISPATCH_OLD=1 asks the chain every time; RECOMP_PB_DISPATCH_CHECK=1
 * asks both and counts any word where they differ. */
enum {
    PK_OTHER, PK_ALPHA_ICW, PK_COLOR_ICW, PK_COLOR_OCW, PK_ALPHA_OCW, PK_FACTOR0,
    PK_FACTOR1, PK_C59, PK_C58, PK_C57, PK_C56, PK_VSH_PROGRAM, PK_VSH_CONSTANT,
    PK_TEX, PK_ATTR_OFFSET, PK_ATTR_FORMAT
};

static int chain_kind(uint32_t method, uint32_t *idx)
{
    *idx = 0;
    if (method >= 0x0260 && method < 0x0280) { *idx = (method - 0x0260) / 4; return PK_ALPHA_ICW; }
    if (method >= 0x0AC0 && method < 0x0AE0) { *idx = (method - 0x0AC0) / 4; return PK_COLOR_ICW; }
    if (method >= 0x1E40 && method < 0x1E60) { *idx = (method - 0x1E40) / 4; return PK_COLOR_OCW; }
    if (method >= 0x0AA0 && method < 0x0AC0) { *idx = (method - 0x0AA0) / 4; return PK_ALPHA_OCW; }
    if (method >= 0x0A60 && method < 0x0A80) { *idx = (method - 0x0A60) / 4; return PK_FACTOR0; }
    if (method >= 0x0A80 && method < 0x0AA0) { *idx = (method - 0x0A80) / 4; return PK_FACTOR1; }
    if (method >= 0x0A20 && method < 0x0A30) { *idx = (method - 0x0A20) / 4; return PK_C59; }
    if (method >= 0x0AF0 && method < 0x0B00) { *idx = (method - 0x0AF0) / 4; return PK_C58; }
    if (method >= 0x09D0 && method < 0x09E0) { *idx = (method - 0x09D0) / 4; return PK_C57; }
    if (method >= 0x0A50 && method < 0x0A60) { *idx = (method - 0x0A50) / 4; return PK_C56; }
    if (method >= 0x0B00 && method < 0x0B80) return PK_VSH_PROGRAM;
    if (method >= 0x0B80 && method < 0x0C00) return PK_VSH_CONSTANT;
    if (method >= NV_TEX_FIRST && method <= NV_TEX_LAST) return PK_TEX;
    if (method >= NV097_SET_VERTEX_DATA_ARRAY_OFFSET
            && method < NV097_SET_VERTEX_DATA_ARRAY_OFFSET + NV_VERTEX_ATTRS * 4) {
        *idx = (method - NV097_SET_VERTEX_DATA_ARRAY_OFFSET) / 4;
        return PK_ATTR_OFFSET;
    }
    if (method >= NV097_SET_VERTEX_DATA_ARRAY_FORMAT
            && method < NV097_SET_VERTEX_DATA_ARRAY_FORMAT + NV_VERTEX_ATTRS * 4) {
        *idx = (method - NV097_SET_VERTEX_DATA_ARRAY_FORMAT) / 4;
        return PK_ATTR_FORMAT;
    }
    return PK_OTHER;
}

static int dispatch_kind(uint32_t method, uint32_t *idx)
{
    static uint8_t kind_tab[0x2000 / 4], idx_tab[0x2000 / 4];
    static int built, mode = -1;            /* mode: 0 table, 1 chain, 2 both */
    static uint64_t checked, differ;
    uint32_t k = (method & 0x1FFCu) / 4, ci;
    int kind;

    if (mode < 0) {
        mode = getenv("RECOMP_PB_DISPATCH_OLD") ? 1
             : getenv("RECOMP_PB_DISPATCH_CHECK") ? 2 : 0;
        if (mode)
            fprintf(stderr, "[PB] state-method dispatch: %s\n",
                    mode == 1 ? "the range-check chain (RECOMP_PB_DISPATCH_OLD)"
                              : "table, checked against the chain");
    }
    if (!built) {
        uint32_t m;
        for (m = 0; m < 0x2000; m += 4) {
            uint32_t i;
            kind_tab[m / 4] = (uint8_t)chain_kind(m, &i);
            idx_tab[m / 4] = (uint8_t)i;
        }
        built = 1;
    }
    if (mode == 1 || method >= 0x2000)
        return chain_kind(method, idx);
    kind = kind_tab[k];
    *idx = idx_tab[k];
    if (mode == 2) {
        int ck = chain_kind(method, &ci);
        checked++;
        if (ck != kind || ci != *idx) {
            if (differ++ < 8)
                fprintf(stderr, "[PB] dispatch differs at 0x%04X: chain %d/%u, table %d/%u\n",
                        method, ck, ci, kind, *idx);
        }
        if ((checked & 0xFFFFF) == 0)
            fprintf(stderr, "[PB] dispatch checked %llu words, differing %llu\n",
                    (unsigned long long)checked, (unsigned long long)differ);
    }
    return kind;
}

/* A run of vertex-program or constant words (TRANSFORM_PROGRAM 0x0B00,
 * TRANSFORM_CONSTANT 0x0B80; inc: the method steps by 4 a word), from the
 * walker: VC3 sends a program and its constants with nearly every vertex-
 * program batch, each word through the switch and a chain of range checks
 * before reaching these two calls. Takes the run when every word is one of
 * them; returns 0 and takes nothing otherwise. */
int nv2a_pb_exec_vsh_run(uint32_t subch, uint32_t method, int inc, const uint32_t *p,
                         uint32_t count)
{
    uint32_t i, last = inc ? method + 4 * (count - 1) : method;

    if (subch != 0 || !count || s_ftrace == 2 || method < 0x0B00 || last >= 0x0C00)
        return 0;
    if (method < 0x0B80 && last >= 0x0B80)
        return 0;                           /* crosses from program to constants */
    for (i = 0; i < count; i++) {
        uint32_t m = inc ? method + 4 * i : method;
        s_reg[m / 4] = p[i];
        if (m < 0x0B80)
            nv2a_vsh_program_word(p[i]);
        else
            nv2a_vsh_constant_word(p[i]);
    }
    return 1;
}

int nv2a_pb_exec_data_run(uint32_t subch, uint32_t method, const uint32_t *p, uint32_t count)
{
    uint32_t i;

    if (subch != 0 || !s_gpu.prim || !count || s_ftrace == 2)
        return 0;
    switch (method) {
    case NV097_ARRAY_ELEMENT16: {
        /* the room left, once: a tight loop the compiler can widen */
        uint32_t room = s_gpu.idx_count + 2 <= NV_MAX_INDICES
                      ? (NV_MAX_INDICES - s_gpu.idx_count) / 2 : 0;
        uint32_t n = count < room ? count : room, *d = &s_gpu.idx[s_gpu.idx_count];
        for (i = 0; i < n; i++) {
            d[2 * i] = p[i] & 0xFFFF;
            d[2 * i + 1] = p[i] >> 16;
        }
        s_gpu.idx_count += 2 * n;
        break;
    }
    case 0x1808: {                          /* ARRAY_ELEMENT32 */
        uint32_t room = NV_MAX_INDICES - s_gpu.idx_count;
        uint32_t n = count < room ? count : room;
        memcpy(&s_gpu.idx[s_gpu.idx_count], p, n * sizeof *p);
        s_gpu.idx_count += n;
        break;
    }
    case NV097_INLINE_ARRAY:
        for (i = 0; i < count && s_gpu.inline_count < NV_MAX_INLINE; i++)
            s_gpu.inline_buf[s_gpu.inline_count++] = p[i];
        break;
    default:
        return 0;
    }
    s_reg[(method & 0x1FFCu) / 4] = p[count - 1];  /* as word by word leaves it */
    {   /* RECOMP_PB_DATARUN_CHECK=1: the same words word by word, compared */
        static int check = -1;
        static uint32_t runs, bad;
        if (check < 0)
            check = getenv("RECOMP_PB_DATARUN_CHECK") != NULL;
        if (check) {
            static uint32_t fast_idx[NV_MAX_INDICES], fast_inl[NV_MAX_INLINE];
            uint32_t i1 = s_gpu.idx_count, n1 = s_gpu.inline_count, i0, n0;
            /* the run's own words: back to where it started */
            i0 = method == NV097_INLINE_ARRAY ? i1
               : i1 - (method == NV097_ARRAY_ELEMENT16 ? 2 * count : count);
            n0 = method == NV097_INLINE_ARRAY ? n1 - count : n1;
            if (i1 >= NV_MAX_INDICES - 2 || n1 >= NV_MAX_INLINE - 1)
                return 1;                   /* clipped at the end: not comparable */
            memcpy(fast_idx, s_gpu.idx + i0, (i1 - i0) * sizeof s_gpu.idx[0]);
            memcpy(fast_inl, s_gpu.inline_buf + n0, (n1 - n0) * 4);
            s_gpu.idx_count = i0;
            s_gpu.inline_count = n0;
            for (i = 0; i < count; i++)
                nv2a_pb_exec_method(subch, method, p[i]);
            runs++;
            if (s_gpu.idx_count != i1 || s_gpu.inline_count != n1
                || memcmp(fast_idx, s_gpu.idx + i0, (i1 - i0) * sizeof s_gpu.idx[0])
                || memcmp(fast_inl, s_gpu.inline_buf + n0, (n1 - n0) * 4))
                bad++;
            if ((runs & 0xFFFF) == 0)
                fprintf(stderr, "[PB] data runs checked %u, differing %u\n", runs, bad);
        }
    }
    return 1;
}

/* An incrementing run of subchannel-0 words from `method`: as many leading
 * words as name registers nv2a_pb_exec_method only mirrors and tallies
 * (learned: each has been through that way once) are taken here, without
 * its per-word checks and dispatch -- VC3 sends every matrix (16 words)
 * and light that way, a draw's worth at a time. Returns how many it took;
 * the walker sends the rest one by one. RECOMP_PB_REGRUN=0: none. */
static uint8_t s_mirror_only[0x2000 / 4];

uint32_t nv2a_pb_exec_reg_run(uint32_t subch, uint32_t method, const uint32_t *p,
                              uint32_t count)
{
    static int on = -1;
    uint32_t i;

    if (on < 0) {
        on = !(getenv("RECOMP_PB_REGRUN") && getenv("RECOMP_PB_REGRUN")[0] == '0');
        if (!on)
            fprintf(stderr, "[PB] register runs: word by word (RECOMP_PB_REGRUN=0)\n");
    }
    if (!on || subch != 0 || s_ftrace == 2)
        return 0;
    for (i = 0; i < count && method + 4 * i < 0x2000; i++) {
        uint32_t m = method + 4 * i;
        if (!s_mirror_only[m / 4])
            break;
        s_reg[m / 4] = p[i];
        note_unhandled(m, p[i]);
    }
    s_gpu.regrun_words += i;
    return i;
}

void nv2a_pb_exec_method(uint32_t subch, uint32_t method, uint32_t param)
{
    static int inited;

    /* BACK_END_WRITE_SEMAPHORE_RELEASE. The title's pointer already names the
     * semaphore word; SET_SEMAPHORE_OFFSET is not added (in X-Men Legends it
     * held 0xFF000000 at times, which put the write outside guest memory). */
    if (subch == 0 && method == 0x1D70 && !s_sem_va && s_sem_resolve) {
        s_sem_va = s_sem_resolve();
        if (s_sem_va)
            fprintf(stderr, "[PB] semaphore target 0x%08X (resolved at the first release)\n",
                    s_sem_va);
    }
    if (subch == 0 && method == 0x1D70 && s_sem_va) {
        uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset();
        __atomic_store_n(&s_release_decoded, param, __ATOMIC_RELAXED);
        /* Deferring, the release is queued behind the draws before it and
         * the submission thread writes it once it has submitted them: the
         * title sees the progress a GPU would report, and the decode goes
         * on (a drain here cost the intro ~5 waits a frame). */
        if (!nv2a_defer_write((volatile uint32_t *)(mem + s_sem_va), param))
            *(volatile uint32_t *)(mem + s_sem_va) = param;
        return;
    }
    if (!inited) {
        inited = 1;
        s_gpu.aa_sx = s_gpu.aa_sy = 1.0f;
        /* Stencil state as the hardware resets it: GL_ALWAYS, masks 0xFF,
         * GL_KEEP, until the title says otherwise. */
        s_reg[0x0364 / 4] = 0x207u;                            /* FUNC */
        s_reg[0x0360 / 4] = s_reg[0x036C / 4] = 0xFFu;         /* MASK, FUNC_MASK */
        s_reg[0x0370 / 4] = s_reg[0x0374 / 4] = s_reg[0x0378 / 4] = 0x1E00u;
        s_gpu.color_mask = 0x01010101u;           /* all channels, as reset */
        {
            int i;
            for (i = 0; i < NV_VERTEX_ATTRS; i++)
                s_gpu.imm_attr[i][3] = 1.0f;
        }
        s_gpu.min_x = s_gpu.min_y = 1e30f;
        s_gpu.max_x = s_gpu.max_y = -1e30f;
    }
    if (subch == 0)                        /* the 3D class's register file */
        s_reg[(method & 0x1FFCu) / 4] = param;
    /* Bring-up: the first parameters each surface method carries. A wrong
     * pitch or clip is indistinguishable from a method never arriving unless
     * the values are visible. Cached: this runs for every method, and an
     * uncached getenv here was a quarter of the executor's time. */
    static int verbose = -1;
    if (verbose < 0)
        verbose = getenv("RECOMP_PB_EXEC_VERBOSE") != NULL;
    if (verbose) {
        static int shown[8];
        int slot = -1;
        switch (method) {
        case NV097_SET_SURFACE_CLIP_HORIZONTAL: slot = 0; break;
        case NV097_SET_SURFACE_CLIP_VERTICAL:   slot = 1; break;
        case NV097_SET_SURFACE_FORMAT:          slot = 2; break;
        case NV097_SET_SURFACE_PITCH:           slot = 3; break;
        case NV097_SET_SURFACE_COLOR_OFFSET:    slot = 4; break;
        case NV097_SET_COLOR_CLEAR_VALUE:       slot = 5; break;
        case NV097_CLEAR_SURFACE:               slot = 6; break;
        default: break;
        }
        if (slot >= 0 && shown[slot]++ < 4)
            fprintf(stderr, "  [GPU] subch %u method 0x%04X param 0x%08X\n",
                    subch, method, param);
    }

    if (s_ftrace == 2) {
        /* RECOMP_FRAME_TRACE_METHODS: every method of the traced frame,
         * less the bulk (vertex data, program and constant uploads). */
        static int all = -1;
        if (all < 0)
            all = getenv("RECOMP_FRAME_TRACE_METHODS") != NULL;
        if (all && !(method >= 0x1800 && method < 0x1A00)
            && !(method >= 0x0B00 && method < 0x0C00))
            fprintf(stderr, "[FTRACE]   m %u:%04X = %08X%c", subch, method,
                    param, 10);
    }
    if (subch == 0 && method >= NV_TEX_FIRST && method <= NV_TEX_LAST) {
        tex_stage_method(method, param);
        return;
    }
    /* XDK D3D's KickOff (found in a title's statically linked D3D, which
     * reads it back; see d3d8ltcg-device-context.md) ends every kick with
     * method 0x0310 on subchannel 5:
     *
     *     ((pushbuffer_address * 8 | (fence & 0x1F)) << 2) | (wrap & 3)
     *
     * The GPU latches it into PGRAPH 0x400B10, and D3D waits there for the
     * kick's fence bits. Unmodelled, 0x400B10 read 0 and the wait ended only
     * when the semaphore happened to be a multiple of 32. (DMA_GET, which D3D
     * reads next, is published by the walk itself; see nv2a_pb_scan.c. The
     * marker's own address is behind the executor's read position, so it is
     * not used for that.)
     *
     * D3D compares the latch's fence bits with the semaphore, so the two have
     * to tell the same story. When a back end names the semaphore the
     * executor writes it from the title's own releases, and the marker agrees
     * with it. A project that mirrors the title's fence instead (the runtime
     * writes "everything submitted is consumed" into the word,
     * xbox_Nv2aMirrorFence) holds D3D's own submitted counter there, which
     * the marker's fence bits do not match, and D3D's wait then lasts for
     * ever: the title froze at the first screen whose walk was long enough to
     * enter it. So for a mirrored fence the latch carries the mirror's fence
     * bits and the marker's address, which is what a GPU that had consumed
     * everything would report. */
    if (method == 0x0310 && subch == 5 && nv2a_pb_dma_walk()) {
        volatile uint32_t *r = xbox_Nv2aRegPtr(0x400B10);

        if (!r)
            return;
        if (s_backend && s_backend->flush) s_backend->flush();
        nv2a_defer_sync(NV2A_SYNC_KICKOFF);
        if (!s_sem_va) {
            uint32_t va = xbox_Nv2aFenceWordVa();

            if (va) {
                uint32_t sem = *(volatile uint32_t *)
                               ((uint8_t *)xbox_GetMemoryOffset() + va);
                param = (param & ~0x7Cu) | ((sem & 0x1Fu) << 2);
            }
        }
        *r = param;
        return;
    }
    if (subch != 0) {                      /* 3D class lives on subchannel 0 */
        /* RECOMP_PB_SUBCH_LOG=1: each distinct (subchannel, method) seen
         * outside the 3D class, once, to tell whether a title drives the 2D
         * objects (surface-2D, image blit) that nothing here models. */
        static int on = -1;
        static uint32_t seen[128];
        static int nseen;
        if (on < 0)
            on = getenv("RECOMP_PB_SUBCH_LOG") != NULL;
        if (on && nseen < 128) {
            uint32_t key = (subch << 16) | method;
            int k;
            for (k = 0; k < nseen && seen[k] != key; k++)
                ;
            if (k == nseen) {
                seen[nseen++] = key;
                fprintf(stderr, "[SUBCH] %u:%04X = %08X\n", subch, method, param);
            }
        }
        note_unhandled(method, param);
        return;
    }
    switch (method) {
    case NV097_SET_SURFACE_CLIP_HORIZONTAL:
        s_gpu.clip_raw_h = param;
        surface_apply_clip();
        break;
    case NV097_SET_SURFACE_CLIP_VERTICAL:
        s_gpu.clip_raw_v = param;
        surface_apply_clip();
        break;
    case NV097_SET_SURFACE_FORMAT:
        s_gpu.format = param;
        surface_apply_clip();
        break;
    case 0x1D98:                       /* SET_CLEAR_RECT_HORIZONTAL */
        s_gpu.clear_rect_h = param;
        s_gpu.clear_rect_set |= 1;
        break;
    case 0x1D9C:                       /* SET_CLEAR_RECT_VERTICAL */
        s_gpu.clear_rect_v = param;
        s_gpu.clear_rect_set |= 2;
        break;
    case NV097_SET_SURFACE_PITCH:
        s_gpu.pitch = param & 0xFFFF;      /* colour pitch; zeta is the top half */
        break;
    case NV097_SET_SURFACE_COLOR_OFFSET:
        if (s_ftrace == 2)
            fprintf(stderr, "[FTRACE] color offset -> %08X%c", param, 10);
        s_gpu.color_offset = param;
        break;
    case NV097_SET_COLOR_CLEAR_VALUE:
        s_gpu.clear_color = param;
        break;
    case NV097_SET_BLEND_ENABLE:
        s_gpu.blend_enable = param;
        break;
    case NV097_SET_BLEND_EQUATION:
        s_gpu.blend_equation = param;
        break;
    case 0x0358:                                  /* SET_COLOR_MASK */
        s_gpu.color_mask = param;
        break;

    /* Register combiners. */
    case 0x0288: s_gpu.rc.final0 = param; break;  /* SPECULAR_FOG_CW0 */
    case 0x028C: s_gpu.rc.final1 = param; break;  /* SPECULAR_FOG_CW1 */
    case 0x1E20: s_gpu.rc.final_c0 = param; break;/* SPECULAR_FOG_FACTOR */
    case 0x1E24: s_gpu.rc.final_c1 = param; break;
    case 0x1E60:                                  /* COMBINER_CONTROL */
        s_gpu.rc.control = param;
        s_gpu.rc_seen = 1;
        break;
    case 0x1E70: s_gpu.rc.stage_program = param; break;
    case 0x17F8: s_gpu.clip_plane_mode = param; break;

    /* Alpha test and fog. */
    case 0x0300: s_gpu.alpha_test = param; break;
    case 0x033C: s_gpu.alpha_func = param; break;
    case 0x0340: s_gpu.alpha_ref = param; break;
    case 0x02A4: s_gpu.fog_enable = param; break;
    case 0x02A8: s_gpu.fog_color = param; break;  /* R in bits 0-7 */
    case 0x029C: s_gpu.fog_mode = param; break;
    case 0x09C0: memcpy(&s_gpu.fog_param[0], &param, 4); break;
    case 0x09C4: memcpy(&s_gpu.fog_param[1], &param, 4); break;
    case 0x17C8:                                  /* CLEAR_REPORT_VALUE */
        nv2a_defer_sync(NV2A_SYNC_REPORT_CLEAR);   /* the back end adds to zpass_count */
        s_gpu.zpass_count = 0;
        break;
    case 0x17CC:                                  /* SET_ZPASS_PIXEL_COUNT_ENABLE */
        s_gpu.zpass_enable = param;
        break;
    case 0x17D0: {                                /* GET_REPORT */
        /* The GPU's answer to a visibility test: 16 bytes at the report
         * DMA offset -- a timestamp, the pixel count, and 0 for "done".
         * Never written, a title polling it (D3D's GetVisibilityTestResult
         * starts the slot at 0xFFFFFFFF) sees every test incomplete. Burnout
         * 3 culls its world with these, so the race's main view drew only
         * the sky while the cube-map passes, which do not test, drew it all.
         * The report DMA object starts at physical 0 here, as D3D sets it. */
        uint8_t *mem = (uint8_t *)xbox_GetMemoryOffset();
        uint32_t at = dma_resolve(param & 0x00FFFFFFu);
        uint64_t stamp = (uint64_t)s_gpu.reports++ * 1000u;
        if (s_backend && s_backend->flush) s_backend->flush();
        nv2a_defer_sync(NV2A_SYNC_REPORT);   /* the count includes the draws before it */
        memcpy(mem + at, &stamp, 8);
        memcpy(mem + at + 8, &s_gpu.zpass_count, 4);
        memset(mem + at + 12, 0, 4);
        break;
    }
    case NV097_SET_BLEND_COLOR:
        s_gpu.blend_color = param;
        break;
    case NV097_SET_BLEND_FUNC_SFACTOR:
        s_gpu.blend_sfactor = param;
        break;
    case NV097_SET_BLEND_FUNC_DFACTOR:
        s_gpu.blend_dfactor = param;
        break;
    case NV097_CLEAR_SURFACE:
        if (s_ftrace == 2)
            fprintf(stderr, "[FTRACE] clear %X surf %08X %ux%u colour %08X%c",
                    param, s_gpu.color_offset, s_gpu.clip_w, s_gpu.clip_h,
                    s_gpu.clear_color, 10);
        clear_surface(param);
        /* Z. A back end that rasterises keeps its own depth buffer, and the
         * software one is never read then: clearing its 4 MB each frame was
         * a fifth of the GPU thread. */
        if ((param & 0x01) && !backend_draws())
            zbuf_clear();
        break;

    case NV097_SET_BEGIN_END:
        if (param) {
            s_gpu.prim = param;
            s_gpu.idx_count = 0;
            s_gpu.inline_count = 0;
            s_gpu.imm_count = 0;
        } else {
            /* Three ways a batch can have arrived, and only one is in use at
             * a time: vertices completed by SET_VERTEX4F, a payload written
             * with INLINE_ARRAY, or indices into the title's own arrays. */
            if (s_gpu.imm_count)
                draw_immediate();
            else if (s_gpu.inline_count)
                draw_inline_array();
            else
                draw_primitive();
            s_gpu.prim = 0;
            s_gpu.inline_count = 0;
            s_gpu.imm_count = 0;
        }
        break;

    case NV097_INLINE_ARRAY:
        /* Vertex data, not a pointer to it. Buffered rather than decoded here
         * because the format is only fully known at END. */
        if (s_gpu.prim && s_gpu.inline_count < NV_MAX_INLINE)
            s_gpu.inline_buf[s_gpu.inline_count++] = param;
        break;

    case NV097_DRAW_ARRAYS: {
        /* The method this title actually draws with, and the reason the
         * executor reported zero draws while geometry was being submitted the
         * whole time: BEGIN_END arrived, END arrived, and in between came a
         * run description rather than the index list the draw path wanted, so
         * every batch ended with idx_count == 0 and was dropped in silence.
         *
         * Expanded into indices because that is what the rasteriser consumes,
         * and an implicit run is just the indices start..start+count-1. */
        uint32_t start = param & 0x00FFFFFFu;
        uint32_t count = ((param >> 24) & 0xFFu) + 1u;
        uint32_t i;

        if (!s_gpu.prim)
            break;
        for (i = 0; i < count && s_gpu.idx_count < NV_MAX_INDICES; i++)
            s_gpu.idx[s_gpu.idx_count++] = start + i;
        break;
    }

    case NV097_ARRAY_ELEMENT16:
        /* Two 16-bit indices per parameter word. */
        if (s_gpu.prim && s_gpu.idx_count + 2 <= NV_MAX_INDICES) {
            s_gpu.idx[s_gpu.idx_count++] = (uint16_t)(param & 0xFFFF);
            s_gpu.idx[s_gpu.idx_count++] = (uint16_t)(param >> 16);
        }
        break;

    case 0x1808:                            /* ARRAY_ELEMENT32: one index */
        if (s_gpu.prim && s_gpu.idx_count < NV_MAX_INDICES)
            s_gpu.idx[s_gpu.idx_count++] = param;
        break;
    case NV097_NO_OPERATION:
        /* Non-zero, it is one of D3D's software methods, which the GPU traps
         * to D3D's interrupt handler on the console. Only the swap's interval
         * matters here (nv2a_flip_hold.h); the rest stays a no-op. */
        if (!nv2a_pb_exec_flip_pacing()) {
            if (!imm_vertex_method(method, param))
                note_unhandled(method, param);   /* as before the hold */
            break;
        }
        if (param)
            xbox_FlipHoldSwap(&s_flip_hold, param);
        return;

    case NV097_SET_FLIP_READ:
        if (s_ftrace == 2)
            fprintf(stderr, "[FTRACE] P_READ %u%c", param, 10);
        s_gpu.flip_read = param;
        return;

    case NV097_SET_FLIP_WRITE:
        if (s_ftrace == 2)
            fprintf(stderr, "[FTRACE] P_WRITE %u%c", param, 10);
        s_gpu.flip_write = param;
        return;

    case NV097_SET_FLIP_MODULO:
        s_gpu.flip_modulo = param;
        return;

    case NV097_FLIP_INCREMENT_WRITE:
        s_gpu.flip_write = s_gpu.flip_modulo
                         ? (s_gpu.flip_write + 1) % s_gpu.flip_modulo
                         : s_gpu.flip_write + 1;
        s_gpu.flips++;
        frame_trace_flip();
        if (prof_on())
            prof_flip();
        return;

    case NV097_FLIP_STALL: {
        /* The flip is measured from the vblank the title swapped in (the
         * walk's start, s_walk_vbl); the hold's clock starts here, before
         * the present below: a vsynced present can hold this thread for a
         * host frame, and that time counts against the hold. */
        uint64_t stall_ns = xbox_HostNowNs();
        int clock_ok;
        uint32_t stall_vbl;
        frame_trace(stall_ns);
        (void)flip_clock(stall_ns, &clock_ok);
        stall_vbl = s_walk_vbl;
        if (s_ftrace == 2)
            fprintf(stderr, "[FTRACE] FLIP_STALL presenting %08X (color now %08X)%c",
                    s_gpu.drawn_offset, s_gpu.color_offset, 10);
        /* The stall ends when the buffer being read is the one just finished.
         * There is no scanout here to wait for, so that is now; when the
         * title may go on is the flip hold's (below). */
        s_gpu.flip_read = s_gpu.flip_write;
        /* And this is a completed swap, which is what a title's own swap
         * counter counts -- see xbox_Nv2aFrameCounterFlip. */
        xbox_Nv2aFrameCounterFlip();
        /* Hand the window a copy of the frame just finished.
         *
         * The buffer the title has finished is the one the last batch drew
         * into, which is what drawn_offset holds and why it exists: by the
         * flip, color_offset has already moved to the next buffer. Copying
         * here, rather than letting the window read guest memory on its own
         * clock, is what stops it showing a surface the rasteriser is still
         * writing. */
        {
            extern void xbox_FramebufferWindowFrameStats(uint32_t);
            static uint32_t draws_at_flip;
            xbox_FramebufferWindowFrameStats(s_gpu.draws - draws_at_flip);
            draws_at_flip = s_gpu.draws;
        }
        /* A back end that renders off the CPU resolves its surfaces into
         * guest memory here, so the present and the dump below read the
         * frame just finished rather than whatever the buffer last held. */
        if (s_backend && s_backend->flip) {
            uint64_t f0 = prof_on() ? xbox_HostNowNs() : 0;
            s_backend->flip();
            if (f0)
                s_prof.flip += xbox_HostNowNs() - f0;
        }
        if (s_gpu.pitch) {
            extern void xbox_FramebufferWindowPresent(uint32_t, uint32_t);
            uint32_t done = s_gpu.drawn_offset ? s_gpu.drawn_offset
                                               : s_gpu.color_offset;
            uint32_t pitch = s_gpu.drawn_offset ? s_gpu.drawn_pitch
                                                : s_gpu.pitch;
            if (done) {
                xbox_FramebufferWindowSet(dma_resolve(done), pitch);
                xbox_FramebufferWindowSetAA(s_gpu.aa_sy > 1.5f ? 2 : 1);
                xbox_FramebufferWindowPresent(dma_resolve(done), pitch);
            }
        }
        {
            /* RECOMP_FB_DUMP_FLIPS: dump every presented frame, not one per
             * report -- a consecutive sequence, which is what a headless
             * recording (frames -> ffmpeg) needs. "1" dumps from boot; any
             * other value names a file, and frames are dumped while it
             * exists, so a capture can start mid-game without writing
             * gigabytes of menus first. */
            static const char *spec = (const char *)-1;
            if (spec == (const char *)-1)
                spec = getenv("RECOMP_FB_DUMP_FLIPS");
            if (spec) {
                int on = strcmp(spec, "1") == 0;
                if (!on) {
                    FILE *f = fopen(spec, "rb");
                    if (f) { fclose(f); on = 1; }
                }
                s_flip_dumping = on;
                if (on)
                    dump_surface_bmp();
            }
        }
        s_gpu.drawn_stale = 1;
        __atomic_fetch_add(&s_script_flips, 1, __ATOMIC_RELAXED);

        if (verbose) {
            static unsigned n;
            if (n++ < 8) {
                fprintf(stderr, "  [GPU] flip %u: read=%u write=%u\n",
                        s_gpu.flips, s_gpu.flip_read, s_gpu.flip_write);
                fflush(stderr);
            }
        }
        /* Arm the hold. Not inside a pushbuffer CALL: the subroutine's
         * return lives in this walk alone, so the hold could not resume
         * there; that flip completes at once and still sets the count the
         * next one is measured from. The swap above (frame counter,
         * present) is counted now, when the hold is armed, not at its
         * release: what the title waits on is GET and the PFB flush, and
         * a title polling its swap counter sees the flip up to a vblank
         * early. */
        if (nv2a_pb_exec_flip_pacing()) {
            extern int nv2a_pb_scan_in_call(void);
            xbox_FlipHoldStall(&s_flip_hold, stall_vbl, stall_ns,
                               clock_ok && !nv2a_pb_scan_in_call());
        }
        return;
    }

    /* Vertex programs and their constants: forwarded as they arrive. */
    case 0x1E94:                                  /* TRANSFORM_EXECUTION_MODE */
        s_gpu.xf_mode = param;
        break;
    case 0x1E98:                                  /* _PROGRAM_CXT_WRITE_EN */
        nv2a_vsh_set_cxt_write(param);
        break;
    case 0x1E9C:                                  /* _PROGRAM_LOAD */
        nv2a_vsh_set_load_slot(param);
        break;
    case 0x1EA0:                                  /* _PROGRAM_START */
        nv2a_vsh_set_start_slot(param);
        break;
    case 0x1EA4:                                  /* _CONSTANT_LOAD */
        nv2a_vsh_set_constant_load(param);
        break;

    /* Fixed-function transform: the composite matrix, 16 floats. The viewport
     * offset arrives in the constant file, above. */
    case 0x0680: case 0x0684: case 0x0688: case 0x068C:
    case 0x0690: case 0x0694: case 0x0698: case 0x069C:
    case 0x06A0: case 0x06A4: case 0x06A8: case 0x06AC:
    case 0x06B0: case 0x06B4: case 0x06B8: case 0x06BC:
        memcpy(&s_gpu.composite[(method - 0x0680) / 4], &param, 4);
        s_gpu.composite_set = 1;
        /* The composite is XFCTX CMAT0, slots 0-3 of the transform-constant
         * file (xemu: vsh_constants[CMAT0 + slot / 4][slot % 4]); D3D may
         * also write it there with CONSTANT_LOAD, see ffp_vertex. */
        nv2a_vsh_constant_component((method - 0x0680) / 16,
                                    ((method - 0x0680) / 4) & 3, param);
        break;

    /* Depth. */
    case 0x030C: s_gpu.depth_test = param; break; /* DEPTH_TEST_ENABLE */
    case 0x0354: s_gpu.depth_func = param; break; /* DEPTH_FUNC */
    case 0x035C: s_gpu.depth_mask = param; break; /* DEPTH_MASK */
    case 0x0214: s_gpu.zeta_offset = param; break;/* SURFACE_ZETA_OFFSET */
    case 0x1D8C: s_gpu.zstencil_clear = param; break; /* ZSTENCIL_CLEAR_VALUE */

    default: {
        /* The methods no case above takes: what kind, from a table built
         * once from chain_kind -- the range checks that were here, in their
         * order -- and the register index within its range. */
        uint32_t idx;
        int kind = dispatch_kind(method, &idx);
        switch (kind) {
        case PK_ALPHA_ICW: s_gpu.rc.alpha_icw[idx] = param; break;
        case PK_COLOR_ICW: s_gpu.rc.color_icw[idx] = param; break;
        case PK_COLOR_OCW: s_gpu.rc.color_ocw[idx] = param; break;
        case PK_ALPHA_OCW: s_gpu.rc.alpha_ocw[idx] = param; break;
        case PK_FACTOR0: s_gpu.rc.factor0[idx] = param; break;
        case PK_FACTOR1: s_gpu.rc.factor1[idx] = param; break;
        /* SET_VIEWPORT_OFFSET / _SCALE. The GPU keeps these in the constant
         * file, at c[59] and c[58] -- exactly where the D3D epilogue reads
         * them -- so they are constants that happen to arrive by method.
         * Dropped, every vertex program put its whole batch at the origin:
         * no 3D anywhere, and a black car on the garage screen. */
        case PK_C59: nv2a_vsh_constant_component(59, idx, param); break;
        case PK_C58: nv2a_vsh_constant_component(58, idx, param); break;
        /* The rest of the transform context that shares the constant file:
         * SET_FOG_PLANE is c[57] and SET_EYE_POSITION c[56]. Vertex programs
         * read them like any constant -- SSX 3's shadow-caster program takes
         * its colour from c[57] -- and dropped, they read whatever an earlier
         * constant upload left there: half its shadow maps came out opaque. */
        case PK_C57: nv2a_vsh_constant_component(57, idx, param); break;
        case PK_C56: nv2a_vsh_constant_component(56, idx, param); break;
        case PK_VSH_PROGRAM: nv2a_vsh_program_word(param); break;   /* TRANSFORM_PROGRAM(i) */
        case PK_VSH_CONSTANT: nv2a_vsh_constant_word(param); break; /* TRANSFORM_CONSTANT(i) */
        case PK_ATTR_OFFSET:
            /* Resolved here, once, so every consumer -- the rasteriser's
             * attribute reads and the diagnostics alike -- sees the same
             * address. A vertex array offset is a DMA-object offset exactly
             * like a surface offset: physical, and addressable only through
             * the window when it names contiguous memory. */
            s_gpu.attr[idx].offset = dma_resolve(param);
            break;
        case PK_ATTR_FORMAT: {
            VertexAttr *a = &s_gpu.attr[idx];
            a->type   =  param        & 0x0F;
            a->size   = (param >> 4)  & 0x0F;
            if (a->size == 7)                   /* SIZE_3W */
                a->size = 3;
            a->stride = (param >> 8)  & 0xFF;
            break;
        }
        case PK_TEX:
            record_tex_reg(method, param);
            if (!imm_vertex_method(method, param))
                note_unhandled(method, param);
            break;
        default:                                /* PK_OTHER */
            if (!imm_vertex_method(method, param)) {
                note_unhandled(method, param);
                /* Nothing but the register mirror and the tally: a run of
                 * such words can take the short way (nv2a_pb_exec_reg_run).
                 * The way a subchannel-0 method goes depends on the method
                 * alone, bar the semaphore release (a back end may name the
                 * semaphore later). */
                if (method != 0x1D70)
                    s_mirror_only[(method & 0x1FFCu) / 4] = 1;
            }
            break;
        }
        break;
    }
    }
}

/* Find where the title actually wrote its quad.
 *
 * The GPU is pointed at a buffer that stays zero, which says the data went
 * somewhere else -- and the only way to find somewhere else is to look for the
 * data. A screen-space quad for a 640x480 target contains 640.0f and 480.0f as
 * floats, which is a distinctive enough pair to search guest RAM for. Whatever
 * address that turns up is where the title's writes are landing, and the
 * difference from the programmed offset is the bug. */
static void find_quad_vertices(void)
{
    const uint32_t W = 0x44200000u;   /* 640.0f */
    const uint32_t H = 0x43F00000u;   /* 480.0f */
    const uint32_t *ram = (const uint32_t *)xbox_GetMemoryOffset();
    uint32_t i, hits = 0;

    fprintf(stderr, "[GPU] searching guest RAM for 640.0f/480.0f pairs...\n");
    for (i = 0x1000 / 4; i < (0x04000000u / 4) - 8 && hits < 12; i++) {
        if (ram[i] != W && ram[i] != H)
            continue;
        /* Both values within a few words of each other: a lone 640.0f is
         * common, the pair much less so. */
        {
            int has_w = 0, has_h = 0;
            uint32_t k;
            for (k = 0; k < 8; k++) {
                if (ram[i + k] == W) has_w = 1;
                if (ram[i + k] == H) has_h = 1;
            }
            if (!has_w || !has_h)
                continue;
        }
        hits++;
        fprintf(stderr, "  [GPU]   0x%08X:", i * 4);
        {
            uint32_t k;
            for (k = 0; k < 8; k++)
                fprintf(stderr, " %08X", ram[i + k]);
        }
        fprintf(stderr, "\n");
        i += 8;
    }
    if (!hits)
        fprintf(stderr, "  [GPU]   none found -- the quad is not in RAM in"
                        " that form\n");
    fflush(stderr);
}

/* Locate NaN-filled transform matrices in guest RAM.
 *
 * A matrix arriving as NaN says the maths went wrong somewhere upstream, and
 * the only way to find where is to find the matrix and watch who writes it.
 * Three consecutive real-indefinite values is a distinctive enough signature:
 * ordinary data does not contain runs of 0xFFC00000. */
static void find_nan_matrices(void)
{
    const uint32_t NAN_NEG = 0xFFC00000u;
    const uint32_t *ram = (const uint32_t *)xbox_GetMemoryOffset();
    uint32_t i, hits = 0;

    fprintf(stderr, "[GPU] searching guest RAM for NaN matrices...\n");
    for (i = 0x1000 / 4; i < (0x04000000u / 4) - 20 && hits < 10; i++) {
        if (ram[i] != NAN_NEG || ram[i + 1] != NAN_NEG || ram[i + 2] != NAN_NEG)
            continue;
        hits++;
        fprintf(stderr, "  [GPU]   0x%08X:", i * 4);
        {
            uint32_t k;
            for (k = 0; k < 16; k++)
                fprintf(stderr, " %08X", ram[i + k]);
        }
        fprintf(stderr, "\n");
        i += 16;
    }
    if (!hits)
        fprintf(stderr, "  [GPU]   none in RAM -- the NaNs are computed into"
                        " registers, not stored\n");
    fflush(stderr);
}

/* Print guest dwords named by RECOMP_PEEK, as hex and as float.
 *
 * Chasing a value backwards means reading it, and a value that is only wrong
 * for one frame in a thousand cannot be caught by stopping. Both
 * interpretations are printed because the question is usually "is this a
 * pointer or a number", and guessing wrong costs a run. */
static void peek_addresses(void)
{
    const char *spec = getenv("RECOMP_PEEK");
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    char buf[256];
    char *tok, *ctx = NULL;

    if (!spec)
        return;
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;
    for (tok = strtok_s(buf, ",", &ctx); tok; tok = strtok_s(NULL, ",", &ctx)) {
        uint32_t va = (uint32_t)strtoul(tok, NULL, 0);
        uint32_t v;
        float f;
        if (va < 0x1000u || va >= 0x04000000u)
            continue;
        v = *(const uint32_t *)(mem + va);
        memcpy(&f, &v, 4);
        fprintf(stderr, "  [PEEK] 0x%08X = %08X  (%g)\n", va, v, f);
    }
    fflush(stderr);
}

/* Walk a pointer chain and print every step.
 *
 * RECOMP_PEEK_CHAIN="0x1315A8,8,0x10,0" starts at that address, and for each
 * offset dereferences the current pointer and adds it. Following a chain by
 * hand costs one run per level; this costs one run for the whole chain, and
 * prints where it goes wrong when a level is null.
 */
static void peek_chain(void)
{
    const char *spec = getenv("RECOMP_PEEK_CHAIN");
    const uint8_t *mem = (const uint8_t *)xbox_GetMemoryOffset();
    char buf[256], *tok, *ctx = NULL;
    uint32_t cur = 0;
    int step = 0;

    if (!spec)
        return;
    strncpy(buf, spec, sizeof(buf) - 1);
    buf[sizeof(buf) - 1] = 0;

    for (tok = strtok_s(buf, ",", &ctx); tok; tok = strtok_s(NULL, ",", &ctx)) {
        uint32_t off = (uint32_t)strtoul(tok, NULL, 0);
        if (step == 0) {
            cur = off;
            fprintf(stderr, "  [CHAIN] start 0x%08X\n", cur);
        } else {
            if (cur < 0x1000u || cur + 4 >= 0x04000000u) {
                fprintf(stderr, "  [CHAIN] step %d: 0x%08X is not a guest"
                                " pointer -- chain ends\n", step, cur);
                return;
            }
            cur = *(const uint32_t *)(mem + cur) + off;
            fprintf(stderr, "  [CHAIN] step %d: deref +0x%X -> 0x%08X\n",
                    step, off, cur);
        }
        step++;
    }
    if (cur >= 0x1000u && cur + 4 < 0x04000000u)
        fprintf(stderr, "  [CHAIN] final value at 0x%08X = 0x%08X\n",
                cur, *(const uint32_t *)(mem + cur));
    fflush(stderr);
}

void nv2a_pb_exec_report(void)
{
    peek_addresses();
    peek_chain();
    if (getenv("RECOMP_FIND_NAN")) {
        /* Every report, not once: the matrix is fine early on and only turns
         * to NaN later, so a single scan at startup finds nothing and says
         * nothing. */
        find_nan_matrices();
    }
    if (getenv("RECOMP_FIND_QUAD")) {
        static int done;
        if (!done) { done = 1; find_quad_vertices(); }
    }
    int i, j;

    {
        /* Frames per second of wall time, from flips between reports.
         * (clock() was the process's CPU time over all its threads -- with
         * three busy ones a second of it passed in a third of a second, and
         * a game at 50 fps read 16.) */
        static uint32_t last_flips;
        static unsigned long last_ms;
        struct timespec ts_;
        unsigned long now;
        clock_gettime(CLOCK_MONOTONIC, &ts_);
        now = (unsigned long)ts_.tv_sec * 1000ul + (unsigned long)(ts_.tv_nsec / 1000000);
        if (last_ms && now > last_ms)
            fprintf(stderr, "[GPU] %.2f fps (%u flips)%c",
                    (s_gpu.flips - last_flips) * 1000.0 / (now - last_ms),
                    s_gpu.flips, 10);
        last_flips = s_gpu.flips;
        last_ms = now;
    }
    flip_hold_report();
    fprintf(stderr, "[GPU] surface 0x%08X pitch %u clip %ux%u+%u+%u"
                    " clears %u | %u unhandled methods (%d distinct), %llu words as"
                    " register runs\n",
            s_gpu.color_offset, s_gpu.pitch, s_gpu.clip_w, s_gpu.clip_h,
            s_gpu.clip_x, s_gpu.clip_y, s_gpu.clears,
            s_gpu.unhandled_total, s_unhandled_count,
            (unsigned long long)s_gpu.regrun_words);
    fprintf(stderr, "[GPU] draws %u (%u with coordinates), %u indices;"
                    " x %.1f..%.1f  y %.1f..%.1f\n",
            s_gpu.draws, s_gpu.nonzero_draws, s_gpu.verts,
            s_gpu.min_x, s_gpu.max_x, s_gpu.min_y, s_gpu.max_y);
    /* One picture per report rather than per clear: a title clears hundreds of
     * times a second and nobody wants that many files. */
    if (!s_flip_dumping)
        dump_surface_bmp();

    /* Drawn and skipped separately: "nothing appeared" and "every batch needed
     * a vertex program we do not run" look identical on screen, and only one
     * of them means the rasteriser is broken. */
    fprintf(stderr, "[GPU] brightest pixel written 0x%08X\n", s_gpu.pixel_max);
    fprintf(stderr, "[GPU] %llu pixels written; draw surface 0x%08X"
                    " -> 0x%08X, clear surface 0x%08X -> 0x%08X\n",
            (unsigned long long)s_gpu.pixels, s_gpu.drawn_offset,
            dma_resolve(s_gpu.drawn_offset), s_gpu.color_offset,
            dma_resolve(s_gpu.color_offset));
    fprintf(stderr, "[GPU] rasterised %u triangles; %u batches skipped as not"
                    " screen-space, %u triangles fully off-surface\n",
            s_gpu.tris_drawn, s_gpu.batches_untransformed,
            s_gpu.tris_skipped_offscreen);
    fprintf(stderr, "[GPU] vertex programs: %u batches, %u vertices;"
                    " %u triangles dropped behind the eye\n",
            s_gpu.batches_program, s_gpu.verts_program, s_gpu.tris_behind);
    if (s_gpu.batches_ffp)
        fprintf(stderr, "[GPU] fixed-function transform: %u batches\n",
                s_gpu.batches_ffp);
    if (s_raw.ff_batches || s_raw.vp_batches || (s_raw.cpu_batches && raw_xf_enabled())
        || (s_raw.vp_cpu_batches && raw_vp_enabled())) {
        fprintf(stderr, "[GPU]   on the back end: %u batches, %u triangles, %u vertices;"
                " on the CPU %u; declined:", s_raw.ff_batches, s_raw.ff_tris,
                s_raw.ff_verts, s_raw.cpu_batches);
        for (i = 0; i < RAW_D_N; i++)
            fprintf(stderr, " %s %u", k_raw_decline[i], s_raw.declined[i]);
        fputc(10, stderr);
        if (s_raw.vp_batches || (s_raw.vp_cpu_batches && raw_vp_enabled()))
            fprintf(stderr, "[GPU]   vertex programs on the back end: %u batches, %u triangles,"
                    " %u vertices; on the CPU %u; checked %u batches (%u vertices), %u with"
                    " %u differing vertices\n", s_raw.vp_batches, s_raw.vp_tris,
                    s_raw.vp_verts, s_raw.vp_cpu_batches, s_raw.vp_checked,
                    s_raw.vp_check_verts, s_raw.vp_mismatch_batches, s_raw.vp_mismatch_verts);
        if (s_raw.vp2d_batches)
            fprintf(stderr, "[GPU]   of them screen space (w = 1): %u; extent asked for %u"
                    " (%u vertices on the CPU); checked: %u screen space, %u starting behind"
                    " the eye\n", s_raw.vp2d_batches, s_raw.ext_batches, s_raw.ext_verts,
                    s_raw.vp_check_2d, s_raw.vp_check_behind);
        if (s_raw.vp_mismatch_verts)
            fprintf(stderr, "[GPU]   program outputs outside the tolerance, the largest"
                    " difference (at value): position %g (%g), colour/fog %g (%g), texture"
                    " coordinate %g (%g)\n", s_raw.vp_worst[0], s_raw.vp_worst_at[0],
                    s_raw.vp_worst[1], s_raw.vp_worst_at[1], s_raw.vp_worst[2],
                    s_raw.vp_worst_at[2]);
        if (s_raw.checked)
            fprintf(stderr, "[GPU]   check: %u batches (%u vertices), %u batches with"
                    " %u differing vertices, %u the CPU dropped whole, %u vertices at"
                    " the eye plane\n", s_raw.checked, s_raw.check_verts,
                    s_raw.mismatch_batches, s_raw.mismatch_verts, s_raw.cpu_aborts,
                    s_raw.eye_plane);
    }
    /* Triangles the CPU transformed: zero-area (or NaN) ones are dropped --
     * they cover no pixel on any rasteriser -- the rest go to the back end
     * when there is one, else to the software rasteriser (drawn, off-surface,
     * pixels: the software rasteriser's own counts). */
    fprintf(stderr, "[GPU]   CPU-transformed triangles: %u zero-area/NaN (no pixels; dropped),"
                    " %u to the back end; software rasteriser: %u off-surface,"
                    " %u drawn; pixels %llu written, %llu depth-failed;"
                    " x %.0f..%.0f y %.0f..%.0f z %g..%g\n",
            s_gpu.xf_degenerate, s_gpu.xf_backend, s_gpu.xf_offscreen, s_gpu.xf_drawn,
            (unsigned long long)s_gpu.xf_pixels,
            (unsigned long long)s_gpu.xf_depth_fail,
            s_gpu.xf_min[0], s_gpu.xf_max[0], s_gpu.xf_min[1], s_gpu.xf_max[1],
            s_gpu.xf_min[2], s_gpu.xf_max[2]);
    {
        fprintf(stderr, "[GPU]   blend pairs (src/dst):");
        for (j = 0; j < s_gpu.blend_npairs; j++)
            fprintf(stderr, " %X/%X", s_gpu.blend_pairs[j] >> 16,
                    s_gpu.blend_pairs[j] & 0xFFFF);
        fputc(10, stderr);
        fprintf(stderr, "[GPU]   program attribute formats (slot:type/size):");
        for (j = 0; j < s_gpu.xf_nfmt; j++)
            fprintf(stderr, " v%u:%u/%u", s_gpu.xf_fmt[j] >> 8,
                    s_gpu.xf_fmt[j] & 15, (s_gpu.xf_fmt[j] >> 4) & 15);
        fprintf(stderr, "\n");
    }

    /* And of the batches that did rasterise, how many sampled anything. A menu
     * that draws its background from one texture and its text from another
     * shows both as flat colour if either half is missing, so the split is
     * what says which half. */
    fprintf(stderr, "[GPU] batches: %u textured, %u with no texcoords,"
                    " %u with texcoords but no usable stage\n",
            s_gpu.batches_textured, s_gpu.batches_no_uv, s_gpu.batches_no_tex);
    for (i = 0; i < s_tex_use_count; i++)
        fprintf(stderr, "  [TEXUSE] 0x%08X %ux%u fmt 0x%02X%s: %u batches\n",
                s_tex_use[i].offset, s_tex_use[i].width, s_tex_use[i].height,
                s_tex_use[i].color,
                d3d8_format_dxt_block_bytes(s_tex_use[i].color) ? " dxt"
                    : d3d8_format_is_swizzled(s_tex_use[i].color) ? " swz" : " lin",
                s_tex_use[i].batches);

    if (getenv("RECOMP_TEX_STATE")) {
        uint32_t k;
        for (k = 0; k < sizeof s_tex_set / sizeof s_tex_set[0]; k++)
            if (s_tex_set[k])
                fprintf(stderr, "  [TEX] 0x%04X = 0x%08X\n",
                        (unsigned)(NV_TEX_FIRST + k * 4), s_tex_reg[k]);
    }

    /* Top ten by frequency: selection sort over a small table, once every few
     * seconds, is not worth a better algorithm.
     *
     * RECOMP_PB_UNHANDLED_ALL lists every one instead. Ten is the right
     * default -- the tail is a long list of state registers nobody needs to
     * read -- but when a title stops and the question is which method it
     * stopped on, the answer is as likely to be the one seen twice as the
     * one seen a thousand times, and ten hides it. */
    {
        int shown = getenv("RECOMP_PB_UNHANDLED_ALL") ? s_unhandled_count : 10;
    for (i = 0; i < shown && i < s_unhandled_count; i++) {
        int best = i;
        for (j = i + 1; j < s_unhandled_count; j++)
            if (s_unhandled[j].count > s_unhandled[best].count)
                best = j;
        if (best != i) {
            PbUnhandled t = s_unhandled[i];
            s_unhandled[i] = s_unhandled[best];
            s_unhandled[best] = t;
        }
        {
            /* The value as well as the count. A method nobody decoded is
             * a guess until you see what it carried: screen coordinates,
             * a 0..1 texcoord and a packed colour are told apart at a
             * glance, and that is what says which vertex encoding a title
             * is using. */
            union { uint32_t u; float f; } v;
            v.u = s_unhandled[i].last_param;
            fprintf(stderr, "  [GPU]   0x%04X x%-8u last=0x%08X (%.4f)\n",
                    s_unhandled[i].method, s_unhandled[i].count,
                    v.u, v.f);
        }
    }
    }
    for (i = 0; i < s_unhandled_count; i++)       /* the sort moved them */
        s_unhandled_slot[(s_unhandled[i].method & 0x1FFC) / 4] = (uint16_t)(i + 1);
    fflush(stderr);
}
