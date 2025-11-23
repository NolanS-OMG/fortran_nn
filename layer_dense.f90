MODULE layer_module
  IMPLICIT NONE
  PRIVATE ! Hace que todo sea privado por defecto

  ! Expone solo el tipo y las interfaces que queremos usar fuera del módulo
  PUBLIC :: layer_dense_type, initialize_layer, forward_pass

  ! =========================================================
  ! 1. Definición del Tipo Derivado (La "Clase")
  ! =========================================================
  TYPE layer_dense_type
    ! Atributos de la clase (weights, biases)
    ! Usamos ALLOCATABLE para que el tamaño se pueda definir en tiempo de ejecución
    REAL, ALLOCATABLE :: weights(:, :)
    REAL, ALLOCATABLE :: biases(:)
    INTEGER :: n_inputs       ! Número de entradas (columnas)
    INTEGER :: n_neurons      ! Número de neuronas (filas)
  END TYPE layer_dense_type

  ! =========================================================
  ! 2. Definición de las Interfaces (Los "Métodos")
  ! =========================================================
  ! Asocia las subrutinas con el tipo para simular métodos
  INTERFACE initialize_layer
    MODULE PROCEDURE init_layer_dense
  END INTERFACE initialize_layer

  INTERFACE forward_pass
    MODULE PROCEDURE forward_layer_dense
  END INTERFACE forward_pass

CONTAINS
  ! Implementación de la inicialización (el constructor __init__)
  SUBROUTINE init_layer_dense(self, n_inputs, n_neurons)
    IMPLICIT NONE
    
    ! Argumentos
    TYPE(layer_dense_type), INTENT(INOUT) :: self
    INTEGER, INTENT(IN) :: n_inputs
    INTEGER, INTENT(IN) :: n_neurons
    
    ! 1. Asignar y guardar dimensiones
    self%n_inputs = n_inputs
    self%n_neurons = n_neurons
    
    ! 2. Inicializar Weights (n_neurons x n_inputs)
    ALLOCATE(self%weights(n_neurons, n_inputs))
    
    ! 3. Inicializar Biases (vector de n_neurons)
    ALLOCATE(self%biases(n_neurons))
    
    ! 4. Inicialización aleatoria de pesos y biases a cero
    CALL RANDOM_NUMBER(self%weights) 
    self%weights = 0.1 * self%weights / REAL(n_inputs)
    
    self%biases = 0.0
  END SUBROUTINE init_layer_dense

  ! Implementación del forward pass (el método forward)
  SUBROUTINE forward_layer_dense(self, inputs, output)
    IMPLICIT NONE
    
    ! Argumentos
    TYPE(layer_dense_type), INTENT(IN) :: self
    REAL, DIMENSION(:, :), INTENT(IN) :: inputs  ! Matriz (batch_size x n_inputs)
    REAL, DIMENSION(:, :), ALLOCATABLE, INTENT(OUT) :: output ! Matriz (batch_size x n_neurons)
    
    INTEGER :: batch_size, n_neurons_out
    
    ! 1. Verificar y asignar la salida
    batch_size = SIZE(inputs, dim=1)
    n_neurons_out = SIZE(self%weights, dim=1)
    
    ! Asegurarse de que el arreglo de salida tenga el tamaño correcto antes de usarlo
    IF (ALLOCATED(output)) THEN
      DEALLOCATE(output)
    END IF
    ALLOCATE(output(batch_size, n_neurons_out))
    
    ! 2. Cálculo principal: Output = Inputs @ Weights^T + Biases
    ! MATMUL( (batch_size x n_inputs) , (n_inputs x n_neurons) )
    ! self%weights está almacenada como (n_neurons x n_inputs), por eso se traspone.
    output = MATMUL(inputs, TRANSPOSE(self%weights))
    
    ! 3. Aplicar Broadcasting de Biases (sumar el vector de biases a cada fila)
    output = output + SPREAD(self%biases, DIM=1, NCOPIES=batch_size)
    
  END SUBROUTINE forward_layer_dense
  
END MODULE layer_module