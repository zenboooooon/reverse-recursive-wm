// Included once in DSDA-Doom 0.27.5 r_main.c. Only use the software renderer.
// Read the map without using gameplay collision routines or their mutable state.
static void uv_chase(void) {
    double rx = -(double)finecosine[viewangle >> ANGLETOFINESHIFT] / FRACUNIT;
    double ry = -(double)finesine[viewangle >> ANGLETOFINESHIFT] / FRACUNIT;
    double dist = 112;
    int i;
    fixed_t aim = viewz;
    sector_t *s;
    for (i=0; i<numlines; ++i) {
        const line_t *l = &lines[i];
        double ax = (double)l->v1->x - viewx, ay = (double)l->v1->y - viewy;
        double den = rx*l->dy - ry*l->dx, t, u;
        if (fabs(den)<1e-7) continue;
        t = (ax*l->dy-ay*l->dx)/den/FRACUNIT;
        if (t < 0 || t > dist+5) continue;
        u = (ax*ry-ay*rx)/den;
        if (u < 0 || u > 1) continue;
        if (l->frontsector && l->backsector &&
            aim>l->frontsector->floorheight+FRACUNIT && aim>l->backsector->floorheight+FRACUNIT &&
            aim<l->frontsector->ceilingheight-FRACUNIT && aim<l->backsector->ceilingheight-FRACUNIT) continue;
        dist = fmax(0,t-5);
    }
    viewx += (fixed_t)(dist*rx*FRACUNIT);
    viewy += (fixed_t)(dist*ry*FRACUNIT);
    s = R_PointInSubsector(viewx,viewy)->sector;
    viewz = (fixed_t)fmin(s->ceilingheight-3*FRACUNIT,
                         fmax(s->floorheight+3*FRACUNIT,aim+22*FRACUNIT));
    walkcamera.type = 2;
}
