# State Space Models (SSM)

The state-space capability of the Silver numerical stack. It owns the
continuous-time system, the rules that turn it into a discrete one, the
discrete transition, the recurrence that runs it over a sequence, the
convolution kernel that answers the same sequence in one pass, the
associative scan that answers the same recurrence in parallel, and the form
whose step size and whose input and output vectors are read from the input
at every position.

Everything here is plain Silver with one dependency: the dense numeric core,
which supplies the dense matrix and the seeded random source.

## Ownership and layering

- **Layer:** neural-network families (layer 4 of the architecture in
  `artificial/NOTE.md`). The bundle owns the state-space *operations* and one
  layer that composes them; the blocks and the workflows live above it.
- **Depends on:** the dense numeric core only (`ndarray.qs` for `Matrix` and
  `RandomSource`).
- **Owns:** the discretization rules, the discrete transition and the system
  that holds it, the recurrence, the convolution kernel and the convolution,
  the associative scan in its sequential, parallel and blocked forms, the
  input-dependent system, the structured transition with a low-rank
  correction, and the layer that holds one system per channel.
- **Must not duplicate:** any later library that needs a state-space
  recurrence, a convolution kernel of a linear system, an associative scan or
  an input-dependent transition must import this bundle rather than write
  its own copy.
- **Must not contain:** an exact softmax attention, a value cache, a
  training loop, a model-file reader or a long-convolution kernel built on a
  Fourier transform. Those belong to the transformer library, the sampling
  bundle, the workflows and the shared Fourier operations.
- **Does not depend on:** a network family. The bundle sits below the
  architecture libraries, so it cannot import a perceptron, a convolutional
  or a transformer bundle. Its own dense transform over the numeric core is
  private machinery, not a second public dense-transform type.

## Modules

| Module | Source file | Responsibility |
| --- | --- | --- |
| `discretization` | `src/discretization.sr` | The rules that turn a continuous system into a discrete one, and the positive step size a system runs at. |
| `system` | `src/system.sr` | The discrete transition and the system that holds it, and the structured transition with a low-rank correction. |
| `recurrence` | `src/recurrence.sr` | The answers of a system over a sequence of inputs, and the state the system ends in. |
| `kernel` | `src/kernel.sr` | The response of a system, the convolution that answers a sequence in one pass, and the answers of a system through its response. |
| `scan` | `src/scan.sr` | The prefix scan of a first-order recurrence, in its sequential, parallel and blocked forms. |
| `selective` | `src/selective.sr` | The system whose step size and whose input and output vectors are read from the input at every position. |
| `layer` | `src/layer.sr` | The layer that holds one system per channel and answers a sequence. |

## The system in one paragraph

A continuous system is

```
x'(t) = A x(t) + B u(t)
y(t)  = C x(t) + D u(t)
```

where `x` is the state, `u` the input and `y` the output. A discrete system
is the same thing with a step:

```
x[t+1] = dA x[t] + dB u[t]
y[t]   = dC x[t] + D u[t]
```

The rules of the `discretization` module turn `A`, `B` and a step size into
`dA` and `dB`. The `system` module holds the result: a transition, a vector
that lets the input into the state, a vector that reads the state, and the
skip, which is the part of the input that reaches the output without
passing through the state.

A system is run in two ways and both answer the same values. The
`recurrence` module walks the sequence one position at a time, carrying the
state. The `kernel` module builds the response of the system - the overlap
of the output vector with the state the system reaches after so many steps -
and convolves the sequence with it.

The state of a system is a first-order recurrence, so the `scan` module can
answer it too: the sequential form walks it, the parallel form joins the
positions in pairs and then in fours, and the blocked form carries the state
of the blocks it has finished into the block it is on.

The `selective` module covers the systems that read their own parameters
from the input: the step size and the input and output vectors are values of
their own at every position, so the recurrence is still a first-order one
and the scan still answers it.

## Choices worth knowing

- **The step size is the only measure of time.** A discrete system has no
  other clock, so every rule needs one, and the step size has to be
  positive. The `softplusStep` rule turns an unconstrained value into a
  positive step size without losing the small values to an underflow.
- **Three rules, one system.** The exact rule holds the input over the step
  and follows the continuous system exactly. The forward rule moves the
  state by the step times the derivative it has at the start of the step.
  The trapezoidal rule moves it by the step times the average of the
  derivative at the two ends of the step. The rules differ only in how well
  they follow the system over one step, and every one of them answers the
  same recurrence in the same shape.
- **The diagonal form is the structured one.** A structured system keeps one
  factor per state and moves its state in time linear in the size of the
  state. The dense form holds a whole matrix and moves the state in time
  quadratic in the size of the state. Both answer the same values, and the
  dense form is the general one.
- **The state starts from nothing.** The first position of a sequence is
  answered from the input alone, and a caller that continues a sequence
  hands the state of the last position over as the starting state.
- **The skip belongs to the input.** The skip is the part of the input that
  reaches the output without passing through the state, so it is added to
  the output and it is not part of the state's output.
- **Everything is real.** The structured form is often written with a
  conjugate-symmetric pair of halves, which needs complex arithmetic. This
  bundle has no complex type, so the diagonal, the dense transition and the
  low-rank correction are all real, and the state size is the number of real
  states.

## Public API

### `discretization`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `DiscretizationKind` | `enum` | The rules: `Exact`, `Euler`, `Bilinear`. |
| `minimumStepSize` | `const float64` | The smallest step size the library accepts. A step of zero would freeze the system and a negative step would run it backwards. |
| `softplusStep` | `float64 softplusStep(float64 value)` | The positive step size drawn from an unconstrained value. A value far below zero keeps its exponential, so a small step size does not disappear into an underflow. |
| `inverseSoftplusStep` | `float64 inverseSoftplusStep(float64 value)` | The value that the positive step size rule turns into the given step size. |
| `diagonalStateFactors` | `float64[] diagonalStateFactors(float64[] continuousDiagonal, float64 stepSize, DiscretizationKind kind)` | The discrete factor of every state of a diagonal continuous system. The answer holds one factor per state. |
| `diagonalInputVector` | `float64[] diagonalInputVector(float64[] continuousInput, float64[] continuousDiagonal, float64 stepSize, DiscretizationKind kind)` | The discrete vector that lets the input into the states of a diagonal continuous system. Under the exact rule a state receives the whole area under the input during the step; under the other two rules it receives the step times the input. |
| `denseTransitionMatrix` | `Matrix denseTransitionMatrix(Matrix continuousTransition, float64 stepSize, DiscretizationKind kind)` | The discrete transition matrix of a dense continuous system. The exact rule is refused, because it needs the exponential of a matrix. |
| `denseInputVector` | `float64[] denseInputVector(Matrix continuousTransition, float64[] continuousInput, float64 stepSize, DiscretizationKind kind)` | The discrete vector that lets the input into the states of a dense continuous system. The exact rule is refused. |

### `system`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `StateTransition` | `construct(float64[] stateFactors, Matrix transitionMatrix, float64[] inputVector, float64[] outputVector, float64 skip)` | The transition of a discrete system. The factors describe the diagonal form and the matrix describes the dense form; exactly one of them describes the transition. The two functions below are the way to build a system. |
| `StateTransition.isDiagonal` | `bool isDiagonal()` | Whether the state moves on one factor per state. |
| `StateTransition.stateSize` | `int stateSize()` | The number of states the system holds. |
| `StateTransition.initialState` | `float64[] initialState()` | The state the system starts from: a state of nothing, so that the first position is answered from the input alone. |
| `StateTransition.advance` | `float64[] advance(float64[] state, float64 input)` | The state after one position. The state moves on its transition and the input enters it through the input vector. |
| `StateTransition.output` | `float64 output(float64[] state, float64 input)` | The output the state and the input answer: the overlap of the output vector with the state, plus the skip times the input. |
| `StateTransition.stateOutput` | `float64 stateOutput(float64[] state)` | The output the state answers on its own. The skip is not part of it, because the skip belongs to the input rather than to the state. |
| `StateTransition.stateFactors` | `float64[] stateFactors()` | The factors of the diagonal form. The caller receives a copy. |
| `StateTransition.transitionMatrix` | `Matrix transitionMatrix()` | The transition matrix of the dense form. The caller receives a copy. |
| `StateTransition.inputVector` | `float64[] inputVector()` | The vector that lets the input into the state. The caller receives a copy. |
| `StateTransition.outputVector` | `float64[] outputVector()` | The vector that reads the state. The caller receives a copy. |
| `StateTransition.skip` | `float64 skip()` | The part of the input that reaches the output without the state. |
| `diagonalTransition` | `StateTransition diagonalTransition(float64[] stateFactors, float64[] inputVector, float64[] outputVector, float64 skip)` | A system whose state moves on one factor per state. |
| `denseTransition` | `StateTransition denseTransition(Matrix transitionMatrix, float64[] inputVector, float64[] outputVector, float64 skip)` | A system whose state moves on a whole matrix. |
| `structuredTransitionMatrix` | `Matrix structuredTransitionMatrix(float64[] diagonal, float64[][] leftCorrection, float64[][] rightCorrection)` | The transition matrix of a system whose transition is a diagonal with a correction of a small rank subtracted from it. The correction is given by two matrices with one row per rank. |

### `recurrence`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `TransitionRun` | `construct(float64[] outputs, float64[] finalState)` | The answers of a system over a sequence, and the state the system ends in. |
| `TransitionRun.outputs` | `float64[] outputs()` | The output of every position. The caller receives a copy. |
| `TransitionRun.finalState` | `float64[] finalState()` | The state the system ends in. The caller receives a copy, and hands it over as the starting state of the next call. |
| `runTransition` | `float64[] runTransition(StateTransition transition, float64[] inputs)` | The outputs of a system over a sequence of inputs, starting from a state of nothing. |
| `runTransitionFrom` | `float64[] runTransitionFrom(StateTransition transition, float64[] initialState, float64[] inputs)` | The same, starting from a state the caller holds. |
| `runTransitionWithState` | `TransitionRun runTransitionWithState(StateTransition transition, float64[] inputs)` | The outputs and the state the system ends in, starting from a state of nothing. |
| `runTransitionFromWithState` | `TransitionRun runTransitionFromWithState(StateTransition transition, float64[] initialState, float64[] inputs)` | The same, starting from a state the caller holds. |

### `kernel`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `transitionKernel` | `float64[] transitionKernel(StateTransition transition, int length)` | The response of a system: the overlap of the output vector with the state the system reaches after so many steps. The answer holds one value per lag. |
| `convolveWithKernel` | `float64[] convolveWithKernel(float64[] inputs, float64[] kernel, float64 skip)` | The convolution of a sequence with a response, plus the skip at every position. |
| `runTransitionByKernel` | `float64[] runTransitionByKernel(StateTransition transition, float64[] inputs)` | The outputs of a system, computed through its response. The answer is the same as the one of the recurrence. |

### `scan`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `scanSequential` | `float64[] scanSequential(float64[] factors, float64[] terms)` | The prefix scan of the recurrence `x[t] = factor[t] * x[t-1] + term[t]`. The scan walks the positions one at a time. |
| `scanParallel` | `float64[] scanParallel(float64[] factors, float64[] terms)` | The same scan, computed by joining the positions in pairs, then in fours, and so on. The number of steps grows with the logarithm of the length of the sequence. |
| `scanBlocked` | `float64[] scanBlocked(float64[] factors, float64[] terms, int blockLength)` | The same scan, computed one block at a time. Every block is scanned on its own and the state of the blocks that came before is carried into the block that is on. |
| `scanComponentsSequential` | `float64[][] scanComponentsSequential(float64[][] factors, float64[][] terms)` | The prefix scan of a recurrence whose state holds one value per component. Every component follows its own recurrence. The factors and the terms hold one vector per position. |
| `scanComponentsParallel` | `float64[][] scanComponentsParallel(float64[][] factors, float64[][] terms)` | The same scan, computed in parallel. |
| `scanComponentsBlocked` | `float64[][] scanComponentsBlocked(float64[][] factors, float64[][] terms, int blockLength)` | The same scan, computed one block at a time. |

### `selective`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `selectiveStateFactors` | `float64[][] selectiveStateFactors(float64[] continuousDiagonal, float64[] stepSizes)` | The factor of every state at every position: the exponential of the step size of the position times the continuous value of the state. The answer holds one vector per position. |
| `selectiveTerms` | `float64[][] selectiveTerms(float64[] stepSizes, float64[][] inputVectors, float64[] inputs)` | The term of every state at every position: the step size of the position times the component of the input vector of the position times the input of the position. |
| `selectiveOutputs` | `float64[] selectiveOutputs(float64[][] states, float64[][] outputVectors, float64[] inputs, float64 skip)` | The output of every position: the overlap of the output vector of the position with the state of the position, plus the skip times the input of the position. |
| `runSelective` | `float64[] runSelective(float64[] continuousDiagonal, float64[] stepSizes, float64[][] inputVectors, float64[][] outputVectors, float64[] inputs, float64 skip)` | The outputs of such a system over a sequence of inputs, computed by the sequential scan. |
| `runSelectiveByScan` | `float64[] runSelectiveByScan(float64[] continuousDiagonal, float64[] stepSizes, float64[][] inputVectors, float64[][] outputVectors, float64[] inputs, float64 skip)` | The same, computed by the parallel scan. |
| `runSelectiveByBlocks` | `float64[] runSelectiveByBlocks(float64[] continuousDiagonal, float64[] stepSizes, float64[][] inputVectors, float64[][] outputVectors, float64[] inputs, float64 skip, int blockLength)` | The same, computed one block at a time. |

### `layer`

| Type or function | Signature | Behavior |
| --- | --- | --- |
| `StateSpaceProjection` | `enum` | The projections a layer holds: `Input`, `Output`. |
| `StateSpaceLayer` | `construct(int hiddenSize, int stateSize, DiscretizationKind kind)` | A layer that holds one system per channel. The input of the layer is turned into the input of the systems by a projection, every system answers its own sequence, and the answers are joined by a second projection. The systems are structured: the transition of a system is diagonal. |
| `StateSpaceLayer.apply` | `float64[][] apply(float64[][] sequence)` | The answer of the layer for a sequence. The input is one vector per position, and the answer is one vector per position. |
| `StateSpaceLayer.seed` | `void seed(RandomSource random, float64 spread)` | Draws the weights of the layer from the given random source. The spread is the width of the uniform draw around zero. The step size of every channel is drawn from the range between the smallest and the largest step size of the layer, and the diagonal of every channel holds one value per state, from the slowest state to the fastest. |
| `StateSpaceLayer.transitionOfChannel` | `StateTransition transitionOfChannel(int channel)` | The system of one channel, built from the parameters of the channel and the rule the layer was made with. |
| `StateSpaceLayer.weight` | `float64 weight(StateSpaceProjection projection, int row, int column)` | The weight of one cell of one projection. |
| `StateSpaceLayer.setWeight` | `void setWeight(StateSpaceProjection projection, int row, int column, float64 value)` | Sets that weight. |
| `StateSpaceLayer.bias` | `float64 bias(StateSpaceProjection projection, int index)` | The bias of one component of one projection. |
| `StateSpaceLayer.setBias` | `void setBias(StateSpaceProjection projection, int index, float64 value)` | Sets that bias. |
| `StateSpaceLayer.channelDiagonal` | `float64[] channelDiagonal(int channel)` | The continuous diagonal of one channel. |
| `StateSpaceLayer.setChannelDiagonal` | `void setChannelDiagonal(int channel, float64[] values)` | Sets that diagonal. |
| `StateSpaceLayer.channelInputVector` | `float64[] channelInputVector(int channel)` | The continuous input vector of one channel. |
| `StateSpaceLayer.setChannelInputVector` | `void setChannelInputVector(int channel, float64[] values)` | Sets that vector. |
| `StateSpaceLayer.channelOutputVector` | `float64[] channelOutputVector(int channel)` | The output vector of one channel. |
| `StateSpaceLayer.setChannelOutputVector` | `void setChannelOutputVector(int channel, float64[] values)` | Sets that vector. |
| `StateSpaceLayer.channelSkip` | `float64 channelSkip(int channel)` | The skip of one channel. |
| `StateSpaceLayer.setChannelSkip` | `void setChannelSkip(int channel, float64 value)` | Sets that skip. |
| `StateSpaceLayer.channelStepSize` | `float64 channelStepSize(int channel)` | The step size of one channel. |
| `StateSpaceLayer.setChannelStepSize` | `void setChannelStepSize(int channel, float64 value)` | Sets that step size. |
| `StateSpaceLayer.hiddenSize` | `int hiddenSize()` | The number of channels the layer holds. |
| `StateSpaceLayer.stateSize` | `int stateSize()` | The number of states every channel holds. |
| `StateSpaceLayer.discretization` | `DiscretizationKind discretization()` | The rule the layer turns its continuous systems into discrete ones with. |

## Build and test

The compiler is the bootstrap compiler in `silverc-rs`. The manifests live at
the project root, one per artifact: `ssm.srp` builds the bundle and
`ssm_checks.srp` builds the check program. A manifest may not name a path
outside its own project root, so every path in it is relative to this folder.

```powershell
# rebuild the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ssm\ssm.srp"

# compile the check program against the bundle
& "E:\silver\silverc-rs\target\release\silverc.exe" "E:\silver\artificial\ssm\ssm_checks.srp"

# run the checks
Set-Location "E:\silver\artificial\ssm\tests"; & ".\output\ssm_checks.exe"
```

Notes on the build:

- **The bundle build is not the validation gate.** Packing a bundle parses
  each module and refuses to write a bundle whose module does not parse, but
  it does not type-check: a library's own standard-library and sibling-bundle
  imports only resolve when a consumer links it. The check project is the
  real gate - it loads the bundle, resolves the module imports, type-checks
  the whole program, and produces the executable.
- **The numeric core is vendored.** The bundle's own `ndarray.qs` dependency
  travels with the bundle and is preserved when the bundle is loaded, so the
  bundle's `Matrix` calls resolve without the consumer doing anything. A
  consumer that calls the numeric core in its own source still imports it
  itself.
- **The check program writes nothing**; it only prints. The working directory
  only matters for the executable path.
- The interpreter reads the check program through its manifest:
  `& "E:\silver\silveri\silveri.exe" "E:\silver\artificial\ssm\ssm_checks.srp"`.

## Validation performed

`tests/ssm_checks.sr` is the check program for this bundle. It prints every
value it computes and **refuses to finish** when an expectation is violated:
the failing expectation is printed and the program ends with a non-zero exit
code. A run that ends with exit code `0` therefore means every expectation
held.

The expected values were worked out by hand from the formulas above, not
taken from a reference implementation.

| Area | What is checked |
| --- | --- |
| Step size | The positive step size of zero, of a small value and of a large value; that the rule and its inverse answer each other. |
| Discretization | The state factors of the exact, the forward and the trapezoidal rule; the input vector of the same three rules; that a state which does not move keeps the whole input over the step; that the dense form and the diagonal form answer the same factors and the same input when the matrix is diagonal; that the dense forward transition is the identity plus the step times the continuous matrix. |
| System | That the system holds one factor per state or a whole matrix; that the state starts from nothing; that one step answers the state and the output; that the dense form of the same system answers the same values; that the structured transition is the diagonal with the correction subtracted from it. |
| Recurrence | The three outputs of a worked example; that a system which starts from a state the caller holds answers from it; that the run answers the state the system ends in; that a system stepped one position at a time answers the same values. |
| Response | The response of a system at four lags; that the convolution with the response answers the same as the recurrence; that the dense form answers the same response; that the response of two states is the sum of their responses. |
| Scan | The three answers of the sequential scan; that the parallel scan and the blocked scan answer the same values for every block length; that the scan of a state with one value per component keeps the components apart in all three forms. |
| Input-dependent system | The two outputs of a worked example; that the parallel and the blocked forms answer the same values; that the system answers the same as a system whose step size and vectors do not change; the factors of two positions with different step sizes. |
| Layer | That the layer answers one vector per position with as many components as it has channels; that the answer is the projection of the input, the answers of the systems and the projection of the output, worked out by hand from the parameters of the layer; that a layer whose weights are all zero answers with its output bias; that the system of a channel holds the factor its parameters describe. |
| Refusals | A step size below the smallest one, an input vector of the wrong length, the exact rule for a dense system, a scan whose factors and terms differ in length, a block of no position, and an input of the wrong length. |
| Constructor refusals | A system whose vectors do not match its states, a layer without channels and a layer without states. |

The compiler results:

| Engine | `ssm_checks` |
| --- | --- |
| bootstrap compiler | passes |
| self-hosted compiler | fails only at the checks that rely on a constructor refusing bad input |
| interpreter | passes |

The self-hosted exception is the recorded constructor-throw defect in
`language gaps/constructor_exception_handling.md`; it affects the same kind of
check in the convolutional, the recurrent, the graph-network, the
spiking-network and the liquid-network bundles. The constructor refusals are
therefore collected in the last group of the check program, so every other
check runs before them.

Three compiler behaviors shaped the code and the checks, and all three are
recorded under `artificial/language gaps/`:

- a bundled static method is not called correctly by every engine, so every
  entry point of this bundle is an instance method or a module-level function
  (`language gaps/bundled_static_method_dispatch.md`);
- a method call used as an array index faulted the compiled program with an
  access violation, so the checks bind every index to a local before
  indexing;
- an element read of a nested array loses its element kind in a string
  concatenation on the bootstrap compiler, so the checks bind a nested row to
  a local before printing it
  (`language gaps/nested_string_array_index.md`).

## Known limitations

- **Everything is real.** There is no complex type, so the structured form is
  not written with the conjugate-symmetric pair of halves it is often given.
  A system that needs complex arithmetic has to be written with a real
  transition of twice the size.
- **No matrix exponential.** The exact rule needs the exponential of the
  state matrix, and the dense numeric core holds no matrix exponential, so
  the rule is offered for the diagonal form only. The dense form answers the
  forward rule and the trapezoidal rule.
- **The solver is private.** The trapezoidal rule needs the inverse of a
  matrix. That operation is a dense numerical one and belongs beside the
  matrix multiplication of the numeric core, so it is private here until the
  core holds it. A later library that needs a solver should not write a
  second one.
- **Two dimensions only.** A sequence is a list of vectors and a vector is a
  list of numbers. There is no shape vector, no rank, no views, no slices,
  no broadcasting and no strided access. The dense numeric core holds the
  matrix and the vector; this bundle adds nothing to that.
- **One element type.** Every number is a `float64`. There is no
  single-precision, integer, complex or boolean storage and no dtype
  attribute.
- **One channel at a time in the operations.** The operations answer one
  system. A model with many systems runs each of them, and the layer is the
  place where that loop is written down once.
- **No batch dimension.** A sequence is one sequence. A caller that holds
  many of them loops over them.
- **The response of a dense system is quadratic in the state size.** The
  response of a diagonal system costs one multiplication per state per lag.
- **The layer has no normalization and no residual.** Those belong to the
  block that owns the layer.
- **The layer's projections are private.** The bundle sits below the
  architecture libraries, so it cannot import a perceptron, a convolutional
  or a transformer bundle. Its own dense transform over the numeric core is
  private machinery, and the weights are reached through the accessors of
  the layer.
- **No gradients and no training.** The bundle holds the forward pass of a
  state-space model. The backward pass belongs to the differentiation bundle
  once it exists.
- **No long-convolution kernel.** The bundle builds the response of a linear
  system directly. A kernel that is built through a Fourier transform is a
  different operation and belongs with the shared Fourier operations.

## Ownership notes and future work

- Later libraries must import `diagonalStateFactors`,
  `diagonalInputVector`, `diagonalTransition`, `runTransition`,
  `transitionKernel`, `scanParallel` and `runSelective` from this bundle. A
  transformer or a recurrent library that needs a state-space recurrence uses
  these; it does not write a second discretization, a second response or a
  second scan.
- The transformer library owns the value cache and the exact softmax
  attention. It does not own the state-space recurrence, and it does not get
  a second copy of the scan from this bundle.
- The liquid-network bundle owns the continuous-time cell and its integration
  methods. A cell whose transition depends on the input is a different
  operation from the input-dependent system here, which holds the
  *discrete* recurrence of a system whose step size and vectors change from
  position to position.
- **The long convolution is a boundary.** A kernel that filters a sequence
  through a Fourier transform is not a state-space response, and it belongs
  with the shared Fourier operations rather than here.
- **The n-dimensional array capability is still missing.** The dense numeric
  core holds a matrix and a vector only. When the shape, the views and the
  broadcasting arrive, the sequences of this bundle should be built on them
  rather than kept as lists of lists.
