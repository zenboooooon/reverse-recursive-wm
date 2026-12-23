/* Read-only sample after P_PlayerThink, P_RunThinkers and P_UpdateSpecials.
 * DSDA-Doom 0.27.5, single-player v109 demos. Index by consumed demo commands. */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "doomstat.h"
#include "info.h"
#include "r_state.h"
#include "p_tick.h"
#include "p_mobj.h"
#include "m_random.h"
#include "dsda/playback.h"

#include <unistd.h>
#include <sys/wait.h>
#include <errno.h>
#include "g_game.h"
static const byte *branch;
static long consumed;
static int begin, end;
void __real_dsda_TryPlaybackOneTick(ticcmd_t *);
void __wrap_dsda_TryPlaybackOneTick(ticcmd_t *cmd) {
    __real_dsda_TryPlaybackOneTick(cmd);
    if (!consumed) {
        begin = atoi(getenv("IDM_BEGIN"));
        end = atoi(getenv("IDM_END"));
    }
    if (branch && consumed>=begin && consumed<end) {
        G_ReadOneTick(cmd,&branch);
    }
    ++consumed;
}
static uint64_t mix(uint64_t h, int64_t v) {
    return (h ^ (uint64_t)v) * UINT64_C(1099511628211);
}
static uint64_t mix_values(uint64_t h, const int *values, size_t count) {
    for (size_t i = 0; i < count; ++i) h = mix(h, values[i]);
    return h;
}
#define FOLD(h,...) do { const int fields[] = {__VA_ARGS__}; h=mix_values(h,fields,sizeof(fields)/sizeof(*fields)); } while(0)
#define FOLD_ARRAY(h,a) do { for (size_t j=0;j<sizeof(a)/sizeof((a)[0]);++j) h=mix(h,(a)[j]); } while(0)
void __real_dsda_WatchPTickCompleted(void);
void __wrap_dsda_WatchPTickCompleted(void) {
    __real_dsda_WatchPTickCompleted();
#ifdef RECORD_PASSAGE
    if (branch && consumed>begin && consumed<=end) {
        const mobj_t *actor=players[0].mo;
        static uint32_t track[120][6];
        uint32_t *row=track[consumed-begin-1];
        row[0]=actor->x; row[1]=actor->y; row[2]=actor->z;
        row[3]=actor->angle; row[4]=gamemap; row[5]=gameepisode;
        if (consumed==end) {
            FILE *out=fopen("passage.bin","ab");
            if (!out || fwrite(track,sizeof(track[0]),end-begin,out)!=(size_t)(end-begin) || fclose(out)) abort();
        }
    }
#endif
    if (!consumed || (consumed!=begin && consumed!=end)) return;
    const player_t *p=&players[0];
    const mobj_t *m=p->mo;
    uint64_t inventory=1, combat=1, world=1, actors=1, random=1;
    FOLD(inventory,m->health,p->health,p->armortype,p->readyweapon,p->pendingweapon,
         p->backpack,p->killcount,p->itemcount,p->secretcount,p->playerstate);
    FOLD_ARRAY(inventory,p->armorpoints); FOLD_ARRAY(inventory,p->ammo);
    FOLD_ARRAY(inventory,p->weaponowned); FOLD_ARRAY(inventory,p->cards); FOLD_ARRAY(inventory,p->powers);
    FOLD(combat,p->attackdown,p->usedown,p->refire,p->damagecount,p->bonuscount,m->tics,
         m->state ? (int)(m->state-states) : -1);
    for (int i=0;i<NUMPSPRITES;++i) {
        const pspdef_t *s=&p->psprites[i];
        FOLD(combat,s->state ? (int)(s->state-states) : -1,s->tics,s->sx,s->sy);
    }
    for (int i=0;i<numsectors;++i) {
        const sector_t *s=&sectors[i];
        FOLD(world,s->floorheight,s->ceilingheight,s->floorpic,s->ceilingpic,s->lightlevel,s->special);
    }
    for (int i=0;i<numlines;++i) FOLD(world,lines[i].special,lines[i].flags);
    for (thinker_t *t=NULL;(t=P_NextThinker(t,th_all));) {
        if (t->function != P_MobjThinker || t==&m->thinker) continue;
        const mobj_t *a=(mobj_t *)t;
        FOLD(actors,a->type,a->x,a->y,a->z,a->angle,a->momx,a->momy,a->momz,
             a->health,a->tics,a->state ? (int)(a->state-states) : -1,
             a->reactiontime,a->threshold,a->movecount,a->movedir);
    }
    /* v109 uses the vanilla gameplay RNG index. pr_misc is cosmetic. */
    FOLD(random,rng.rndindex);
    FILE *f=fopen("endpoint.txt","a");
    if (!f) abort();
    fprintf(f,"%ld %d %d %d %d %d %u %d %d %d %llu %llu %llu %llu %llu\n",
        consumed,gameepisode,gamemap,m->x,m->y,m->z,m->angle,m->momx,m->momy,m->momz,
        (unsigned long long)inventory,(unsigned long long)combat,(unsigned long long)world,
        (unsigned long long)actors,(unsigned long long)random);
    fclose(f);
    if (branch) _exit(0);
    if (consumed==begin && getenv("IDM_BATCH")) {
        FILE *input=fopen("commands.bin","rb");
        if (!input || (end-begin!=40 && end-begin!=120)) _exit(91);
        const size_t bytes=4*(end-begin); byte buf[480];
        while (fread(buf,1,bytes,input)==bytes) {
            pid_t pid=fork();
            if (pid<0) _exit(92);
            if (pid==0) {
                static byte wire[480];
                for (size_t i=0;i<bytes;++i) wire[i]=buf[i];
                branch=wire;
                return;
            }
            int status;
            pid_t got;
            do { got=waitpid(pid,&status,0); } while(got<0 && errno==EINTR);
            if (got!=pid || !WIFEXITED(status) || WEXITSTATUS(status)!=0) _exit(93);
        }
        _exit(ferror(input)?94:0);
    }
}
