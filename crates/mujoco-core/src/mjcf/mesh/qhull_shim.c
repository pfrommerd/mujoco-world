#include <stdint.h>
#include <stdio.h>

#include "libqhull_r/qhull_ra.h"

int mujoco_core_qhull_graph(const double* points, int numpoints, int maxhullvert,
                            int32_t* graph, int graph_capacity) {
  qhT qh_qh;
  qhT* qh = &qh_qh;
  int curlong = 0;
  int totlong = 0;
  char options[64] = "qhull Qt";

  if (maxhullvert >= 4 && maxhullvert < numpoints) {
    snprintf(options, sizeof(options), "qhull Qt Q9 TA%d", maxhullvert - 4);
  }

  qh_zero(qh, stderr);
  int exitcode = qh_new_qhull(qh, 3, numpoints, (coordT*)points, qh_False,
                              options, NULL, stderr);
  int result = -exitcode;
  if (!exitcode) {
    qh_triangulate(qh);
    qh_vertexneighbors(qh);
    int numvert = qh->num_vertices;
    int numface = qh->num_facets;
    int graph_size = 2 + 3 * numvert + 6 * numface;
    if (graph_size > graph_capacity) {
      exitcode = qh_ERRmem;
    } else {
      facetT* facet;
      facetT** facetp;
      vertexT* vertex;
      vertexT** vertexp;
      vertexT* vertex1;
      vertexT** vertex1p;
      graph[0] = numvert;
      graph[1] = numface;
      int* vert_edgeadr = graph + 2;
      int* vert_globalid = graph + 2 + numvert;
      int* edge_localid = graph + 2 + 2 * numvert;
      int* face_globalid = graph + 2 + 3 * numvert + 3 * numface;
      int i = 0;
      int adr = 0;
      int ok = 1;
      FORALLvertices {
        int pid = qh_pointid(qh, vertex->point);
        if (pid < 0 || pid >= numpoints) {
          ok = 0;
          break;
        }
        vert_edgeadr[i] = adr;
        vert_globalid[i] = pid;
        int start = adr;
        FOREACHsetelement_(facetT, vertex->neighbors, facet) {
          int cnt = 0;
          FOREACHsetelement_(vertexT, facet->vertices, vertex1) {
            cnt++;
            int pid1 = qh_pointid(qh, vertex1->point);
            if (pid1 < 0 || pid1 >= numpoints) {
              ok = 0;
              break;
            }
            if (pid != pid1) {
              int j;
              for (j = start; j < adr; j++) {
                if (pid1 == edge_localid[j]) break;
              }
              if (j >= adr) edge_localid[adr++] = pid1;
            }
          }
          if (!ok || cnt != 3) {
            ok = 0;
            break;
          }
        }
        if (!ok) break;
        edge_localid[adr++] = -1;
        i++;
      }
      if (!ok || i != numvert || adr != numvert + 3 * numface) {
        exitcode = qh_ERRqhull;
      }
      int face = 0;
      FORALLfacets {
        if (exitcode) break;
        int index = 0;
        int order[3] = {0, 1, 2};
        if (facet->toporient) {
          order[0] = 1;
          order[1] = 0;
        }
        FOREACHsetelement_(vertexT, facet->vertices, vertex) {
          if (index >= 3) {
            exitcode = qh_ERRqhull;
            break;
          }
          int id = qh_pointid(qh, vertex->point);
          if (id < 0 || id >= numpoints) {
            exitcode = qh_ERRqhull;
            break;
          }
          face_globalid[3 * face + order[index++]] = id;
        }
        if (exitcode) {
          break;
        }
        if (index != 3) {
          exitcode = qh_ERRqhull;
          break;
        }
        face++;
      }
      if (!exitcode) {
        result = graph_size;
      } else {
        result = -exitcode;
      }
    }
  }

  qh_freeqhull(qh, !qh_ALL);
  qh_memfreeshort(qh, &curlong, &totlong);
  return result;
}
