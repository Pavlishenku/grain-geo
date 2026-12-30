/* The binary interface of the user-defined soil models of Grain. This
 * file is all that a model needs: plain C, no other header of Grain. A library (.so, .dll) exports `udsm`, and `udsm_describe` if it names
 * its models, parameters and state variables.
 *
 * Conventions: SI units (Pa, m, s, degrees Celsius). Stresses are effective,
 * tension positive. Vectors of six components: xx, yy, zz, xy, yz, zx, the shear
 * strains being gamma = 2 epsilon; yz and zx are zero in a plane model. y points
 * up. In axisymmetry x is the radius and zz the hoop direction. Matrices of
 * 6 x 6, row by row. Pore pressures are positive in compression.
 *
 * The function may be called from several threads at once only if it says so
 * (GRAIN_UDSM_REENTRANT); otherwise Grain calls it one point at a time. */
#ifndef GRAIN_UDSM_H
#define GRAIN_UDSM_H

#if defined(_WIN32)
#define GRAIN_UDSM_EXPORT __declspec(dllexport)
#else
#define GRAIN_UDSM_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* the tasks */
enum {
  /* state <- the state variables of a point put in place under sig0, with the OCR and
     POP of the context */
  GRAIN_UDSM_INITIALISE = 1,
  /* sig, state <- after the strain increment deps over the time dt; status <- the
     state of the point (below). dt is 0 in a phase without duration, and in a plastic
     phase for a model that is not time-dependent. A model that calculates its own
     excess pore pressure gives it in pw_out */
  GRAIN_UDSM_UPDATE = 2,
  /* D <- d sig / d deps at the end of the increment: the arguments are those of
     the update, sig and state its results */
  GRAIN_UDSM_TANGENT = 3,
  /* status <- the number of state variables */
  GRAIN_UDSM_STATE_COUNT = 4,
  /* status <- the sum of the attributes below */
  GRAIN_UDSM_ATTRIBUTES = 5,
  /* D <- the elastic matrix under sig0, state0; Kw_n <- the stiffness of the water, if
     the model has its own */
  GRAIN_UDSM_ELASTIC = 6
};

/* the attributes */
enum {
  GRAIN_UDSM_UNSYMMETRIC = 1,    /* D of the tangent is not symmetric */
  GRAIN_UDSM_TIME_DEPENDENT = 2, /* the stress depends on dt */
  GRAIN_UDSM_HAS_TANGENT = 4,    /* the task 3 is programmed; otherwise Grain takes finite differences of the update */
  GRAIN_UDSM_REENTRANT = 8,      /* may be called from several threads at once */
  GRAIN_UDSM_REDUCES = 16        /* the update divides the strengths by the msf of the context (safety phases) */
};

/* the status of an update */
enum {
  GRAIN_UDSM_ELASTIC_POINT = 0,
  GRAIN_UDSM_FAILURE = 1,
  GRAIN_UDSM_TENSION = 2,
  GRAIN_UDSM_CAP = 3,
  GRAIN_UDSM_CAP_AND_SHEAR = 4,
  GRAIN_UDSM_SHEAR_HARDENING = 5,
  GRAIN_UDSM_SMALLER_STEP = -1, /* no solution for this increment: Grain tries a smaller one */
  GRAIN_UDSM_STOP = -2          /* the calculation stops, with the message of the context */
};

/* what the model may know of its point. Later versions append members: `size` tells
   those that are there */
typedef struct GrainUdsmContext {
  int size;           /* of this structure, in bytes */
  int model;          /* number of the model in the library, from 1 */
  int element, point; /* from 1; 0 outside a mesh (laboratory test) */
  double x, y, z;     /* of the point [m] */
  int phase;          /* from 1; 0 outside a project */
  int step;           /* of the calculation, from 1, at this point */
  int iteration;      /* in the step, from 1 */
  double time;        /* at the start of the step, since the soil was placed [s] */
  int undrained;      /* 1: Grain adds the stiffness of the water */
  double OCR, POP;    /* overconsolidation of the material [-], [Pa] */
  double length;      /* of the element about the point [m] */
  double msf;         /* the strength reduction of a safety phase, otherwise 1 */
  double saturation;  /* degree of saturation at the start of the step [-] */
  double suction;     /* at the start of the step [Pa], >= 0 */
  char* message;      /* text of a refusal or of a stop, UTF-8 */
  int message_size;   /* of `message`, final zero included */
} GrainUdsmContext;

/* returns 0; another value refuses the call (unknown model, wrong parameters),
   with the message of the context */
typedef int (*GrainUdsm)(int task, const GrainUdsmContext* context, const double* props, int nprops, const double* sig0,
                         const double* state0, int nstate, const double* deps, double dt, double pw, double* sig,
                         double* state, double* D, double* pw_out, double* Kw_n, int* status);

/* the items of udsm_describe; `index` from 1 */
enum {
  GRAIN_UDSM_MODEL_COUNT = 1,     /* returned */
  GRAIN_UDSM_MODEL_NAME = 2,      /* in `text` */
  GRAIN_UDSM_PARAMETER_COUNT = 3, /* returned */
  GRAIN_UDSM_PARAMETER_NAME = 4,
  GRAIN_UDSM_PARAMETER_UNIT = 5,
  GRAIN_UDSM_STATE_NAME = 6,
  GRAIN_UDSM_STATE_UNIT = 7
};

typedef int (*GrainUdsmDescribe)(int model, int item, int index, char* text, int size);

#ifdef __cplusplus
}
#endif

#endif
