/* Post-physics single-player trace for a verified DSDA-Doom v109 replay.
 * The separate level_complete row is emitted only when DSDA processes an exit.
 * consumed is the 1-based number of demo commands consumed, even between maps.
 */
#include <stdio.h>
#include <stdlib.h>
#include "doomstat.h"
#include "p_mobj.h"
#include "dsda/playback.h"

static long consumed;
static FILE *trace;

static void sample(const char *event)
{
    const player_t *player = &players[0];
    const mobj_t *body = player->mo;
    static fixed_t x, y, z;
    static angle_t yaw;
    if (!consumed)
        return;
    /* G_PlayerFinishLevel clears mo before DSDA reports the completed level.
     * Keep the final post-physics pose in that event's otherwise live row. */
    if (body) {
        x = body->x;
        y = body->y;
        z = body->z;
        yaw = body->angle;
    }
    if (!trace) {
        const char *path = getenv("UV_GAMEPLAY_TRACE");
        if (!path || !*path)
            return;
        trace = fopen(path, "w");
        if (!trace) {
            perror(path);
            exit(EXIT_FAILURE);
        }
        fputs("event,consumed,gametic,leveltime,episode,map,x,y,z,yaw_deg,hp,dead,playerstate,kills,total_kills,secrets,total_secrets\n", trace);
    }
    fprintf(trace, "%s,%ld,%d,%d,%d,%d,%.8f,%.8f,%.8f,%.8f,%d,%d,%d,%d,%d,%d,%d\n",
            event, consumed, gametic, leveltime, gameepisode, gamemap,
            x / 65536., y / 65536., z / 65536.,
            (unsigned)yaw * (360. / 4294967296.), player->health,
            player->playerstate == PST_DEAD, player->playerstate,
            player->killcount, totalkills, player->secretcount, totalsecret);
}

void __real_dsda_TryPlaybackOneTick(ticcmd_t *cmd);
void __wrap_dsda_TryPlaybackOneTick(ticcmd_t *cmd)
{
    __real_dsda_TryPlaybackOneTick(cmd);
    ++consumed;
}

void __real_dsda_WatchPTickCompleted(void);
void __wrap_dsda_WatchPTickCompleted(void)
{
    __real_dsda_WatchPTickCompleted();
    sample("tic");
}

void __real_dsda_WatchLevelCompletion(void);
void __wrap_dsda_WatchLevelCompletion(void)
{
    __real_dsda_WatchLevelCompletion();
    sample("level_complete");
}
