

# Plantilla de Proyecto de PyTorch para Procesamiento del Lenguaje Natural
Este repositorio se construye principalmente sobre el repositorio de [victoresque](https://github.com/victoresque/pytorch-template), que es un proyecto perfecto para tareas de visión por computadora. Sin embargo, carecía de configuración para tareas de Procesamiento del Lenguaje Natural (NLP), que son obviamente diferentes de las tareas de visión por computadora o series temporales.

En los últimos años se han publicado muchos grandes frameworks de NLP, como AllenNLP, fasttext, torchtext, fastai, pytorch-nlp, etc. Sin embargo, esto trajo una gran complejidad y caos en la selección y uso de estos frameworks. Todos tienen ventajas y desventajas entre sí. No es fácil aprovecharlos juntos y hay que tomar una decisión. En este proyecto, mi objetivo es proporcionar **una estructura de proyecto de bajo nivel** en la que cualquier ventaja de estos frameworks pueda explotarse fácilmente. Por ejemplo, en el proyecto de muestra usé Incrustaciones (Embeddings) de Glove utilizando pytorch-nlp, y todo lo que necesitaba fue escribir una clase envoltorio (wrapper) simple. 

¡Esperamos que lo disfruten y cualquier comentario es bienvenido!!! 

<!-- @import "[TOC]" {cmd="toc" depthFrom=1 depthTo=6 orderedList=false} -->

<!-- code_chunk_output -->

* [Plantilla de Proyecto de PyTorch para NLP](#pytorch-template-project)
	* [Requisitos](#requirements)
	* [Características](#features)
	* [Estructura de Carpetas](#folder-structure)
	* [Uso](#usage)
		* [Formato del archivo de configuración](#config-file-format)
		* [Uso de archivos de configuración](#using-config-files)
		* [Reanudación desde checkpoints](#resuming-from-checkpoints)
    * [Uso de múltiples GPUs](#using-multiple-gpu)
	* [Personalización](#customization)
		* [Opciones personalizadas de CLI](#custom-cli-options)
		* [Cargador de Datos (Data Loader)](#data-loader)
		* [Entrenador (Trainer)](#trainer)
		* [Incrustaciones (Embedding)](#embedding)
		* [Modelo](#model)
		* [Pérdida y métricas](#loss-and-metrics)
			* [Múltiples métricas](#multiple-metrics)
		* [Registro adicional](#additional-logging)
		* [Datos de validación](#validation-data)
		* [Checkpoints](#checkpoints)
    * [Visualización con TensorboardX](#tensorboardx-visualization)
	* [Contribuciones](#contributing)
	* [Tareas pendientes (TODOs)](#todos)
	* [Licencia](#license)
	* [Agradecimientos](#acknowledgments)

<!-- /code_chunk_output -->

## Requisitos
* Python >= 3.5
* PyTorch >= 1.0.1.post2
* PyTorch-NLP >= 0.3.7.post1
* tqdm (Opcional para `test.py`)
* tensorboard >= 1.13.1 (Opcional para TensorboardX)
* tensorboardX >= 1.6 (Opcional para TensorboardX)

## Características
* Estructura de carpetas clara adecuada para proyectos de Procesamiento del Lenguaje Natural.
* Soporte para archivos de configuración `.json` para un ajuste de parámetros conveniente.
* Capacidad para hacer uso de diferentes frameworks de NLP así como métodos personalizados
* Opciones de línea de comandos personalizables para un ajuste de parámetros más conveniente.
* Guardado y reanudación de checkpoints (puntos de control).
* Clases base abstractas para un desarrollo más rápido: 
  * `BaseTrainer` maneja el guardado/reanudación de checkpoints, registro del proceso de entrenamiento, y más.
  * `BaseDataLoader` maneja la generación de lotes (batches), aleatorización de datos y división de datos de validación.
  * `BaseModel` proporciona un resumen básico del modelo.
  * `BaseEmbedding` maneja las Incrustaciones (Embeddings) #TODO

## Estructura de Carpetas
  ```bash
  pytorch-nlp-project-template/
  │
  ├── train.py - main script to start training
  ├── test.py - evaluation of trained model
  │
  │
  ├── config.json - holds configuration for training
  ├── parse_config.py - class to handle config file and cli options
  │
  ├── new_project.py - initialize new project with template files
  │
  ├── base/ - abstract base classes
  │   ├── base_embedding.py
  │   ├── base_data_loader.py
  │   ├── base_model.py
  │   └── base_trainer.py
  │  
  │
  ├── data_loader/ - anything about data loading goes here
  │   └── data_loaders.py
  │
  ├── data/ - default directory for storing input data
  │
  │
  ├── datasets/ - datasets that will be used in dataloaders
  │
  │
  ├── model/ - models, losses, and metrics
  │   ├── model.py
  │   ├── metric.py
  │   └── loss.py
  │
  │
  ├──embedding/ - embeddings (custom or pretrained any transformer)
  │   └── embedding.py
  │
  ├── saved/
  │   ├── models/ - trained models are saved here
  │   └── log/ - default logdir for tensorboardX and logging output
  │
  ├── trainer/ - trainers
  │   └── trainer.py
  │
  ├── logger/ - module for tensorboardX visualization and logging
  │   ├── visualization.py
  │   ├── logger.py
  │   └── logger_config.json
  │  
  └── utils/ - small utility functions
  │   ├── util.py
  │   ├── vocab.py
  │   └── ...
  ```

## Uso
El código en este repositorio es un ejemplo de Modelado del Lenguaje con datos de episodios de Rick y Morty para la plantilla de proyecto NLP, inspirado en [esta publicación de Medium](https://medium.com/dsc-manipal/generating-rick-and-morty-episodes-2413b608cd5).
Prueba `python train.py -c config.json` para ejecutar el código.

### Formato del archivo de configuración
Los archivos de configuración están en formato `.json`:
```javascript
{
  "name": "Rick_And_Morty",
  "n_gpu": 1,
  "embedding": {
    "type": "GloveEmbedding",
    "args": {
      "name": "6B",
      "dim": 100
    }
  },
  "arch": {
    "type": "MortyFire",
    "args": {
      "lstm_size": 256,
      "seq_length": 20,
      "num_layers": 2,
      "lstm_dropout": 0.3,
      "fc_dropout": 0.3
    }
  },
  "data_loader": {
    "type": "RickAndMortyDataLoader",
    "args": {
      "data_dir": "data/rick_and_morty",
      "seq_length": 20,
      "vocab_size": 1000,
      "batch_size": 256,
      "shuffle": true,
      "validation_split": 0.2
    }
  },
  "optimizer": {
    "type": "Adam",
    "args": {
      "lr": 0.001,
      "weight_decay": 0,
      "amsgrad": true
    }
  },
  "loss": "cross_entropy",
  "metrics": [
    "accuracy"
  ],
  "lr_scheduler": {
    "type": "StepLR",
    "args": {
      "step_size": 50,
      "gamma": 0.1
    }
  },
  "trainer": {
    "epochs": 20,
    "save_dir": "saved/",
    "save_period": 1,
    "verbosity": 2,
    "monitor": "min val_loss",
    "early_stop": 10,
    "tensorboardX": true
  }
}
```

Agrega configuraciones adicionales si es necesario.

### Uso de archivos de configuración
Modifica las configuraciones en los archivos `.json`, luego ejecuta:

  ```bash
  python train.py --config config.json
  ```

### Reanudación desde checkpoints
Puedes reanudar desde un checkpoint guardado previamente mediante:

  ```bash
  python train.py --resume path/to/checkpoint
  ```

### Uso de múltiples GPUs
Puedes habilitar el entrenamiento en múltiples GPUs estableciendo el argumento `n_gpu` del archivo de configuración en un número mayor.
Si se configura para usar un número menor de GPUs que las disponibles, por defecto se usarán los primeros n dispositivos.
Especifica los índices de las GPUs disponibles mediante la variable de entorno cuda.
  ```bash
  python train.py --device 2,3 -c config.json
  ```
  Esto es equivalente a
  ```bash
  CUDA_VISIBLE_DEVICES=2,3 python train.py -c config.py
  ```

## Personalización

### Inicialización del proyecto
Usa el script `new_project.py` para crear el directorio de tu nuevo proyecto con los archivos de la plantilla.
`python new_project.py ../NewProject` luego se creará una nueva carpeta de proyecto llamada 'NewProject'.
Este script filtrará archivos innecesarios como caché, archivos de git o el archivo readme. 

### Opciones personalizadas de CLI

Cambiar los valores del archivo de configuración es una forma limpia, segura y fácil de ajustar hiperparámetros. Sin embargo, a veces
es mejor tener opciones de línea de comandos si algunos valores necesitan cambiarse con mucha frecuencia o rapidez.

Esta plantilla utiliza las configuraciones almacenadas en el archivo json por defecto, pero registrando opciones personalizadas de la siguiente manera
puedes cambiar algunas de ellas usando banderas (flags) de CLI.

  ```python
  # simple class-like object having 3 attributes, `flags`, `type`, `target`.
  CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
  options = [
      CustomArgs(['--lr', '--learning_rate'], type=float, target=('optimizer', 'args', 'lr')),
      CustomArgs(['--bs', '--batch_size'], type=int, target=('data_loader', 'args', 'batch_size'))
      # options added here can be modified by command line flags.
  ]
  ```
El argumento `target` debe ser una secuencia de claves, que se utilizan para acceder a esa opción en el diccionario de configuración. En este ejemplo, `target` 
para la opción de tasa de aprendizaje es `('optimizer', 'args', 'lr')` porque `config['optimizer']['args']['lr']` apunta a la tasa de aprendizaje.
`python train.py -c config.json --bs 256` ejecuta el entrenamiento con las opciones dadas en `config.json` excepto por el `tamaño de lote (batch size)`
que se incrementa a 256 mediante opciones de línea de comandos.


### Cargador de Datos (Data Loader)
* **Escribiendo tu propio cargador de datos**

1. **Heredar ```BaseDataLoader```**

    `BaseDataLoader` es una subclase de `torch.utils.data.DataLoader`, puedes usar cualquiera de ellos.

    `BaseDataLoader` maneja:
    * Generación del siguiente lote (batch)
    * Aleatorización de datos
    * Generación del cargador de datos de validación llamando a
    `BaseDataLoader.split_validation()`

* **Uso de DataLoader**

  `BaseDataLoader` es un iterador, para recorrer los lotes (batches):
  ```python
  for batch_idx, (x_batch, y_batch) in data_loader:
      pass
  ```
* **Ejemplo**

  Por favor, consulta `data_loader/data_loaders.py` para un ejemplo de carga de datos MNIST.

### Entrenador (Trainer)
* **Escribiendo tu propio entrenador**

1. **Heredar ```BaseTrainer```**

    `BaseTrainer` maneja:
    * Registro del proceso de entrenamiento
    * Guardado de checkpoints
    * Reanudación de checkpoints
    * Monitoreo de rendimiento reconfigurable para guardar el mejor modelo actual y detención anticipada (early stopping) del entrenamiento.
      * Si la configuración `monitor` está establecida en `max val_accuracy`, lo que significa que el entrenador guardará un checkpoint `model_best.pth` cuando la `precisión de validación (validation accuracy)` del epoch reemplace el `máximo` actual.
      * Si se establece la configuración `early_stop`, el entrenamiento se terminará automáticamente cuando el rendimiento del modelo no mejore durante un número dado de epochs. Esta función se puede desactivar pasando 0 a la opción `early_stop`, o simplemente borrando la línea de configuración.

2. **Implementación de métodos abstractos**

    Necesitas implementar `_train_epoch()` para tu proceso de entrenamiento, si necesitas validación entonces puedes implementar `_valid_epoch()` como en `trainer/trainer.py`

* **Ejemplo**

  Por favor, consulta `trainer/trainer.py` para el entrenamiento de MNIST.
  
### Incrustaciones (Embedding)
* **Escribiendo tu propia incrustación**

1. **Heredar `BaseModel`**

    `BaseEmbedding` maneja:
    * Heredado de `torch.nn.Module`
    * `__str__`: Modifica la función nativa `print` para imprimir el número de parámetros entrenables.

2. **Implementación de métodos abstractos**

    `TODO`
    Implementa el método de paso hacia adelante `forward()`

* **Ejemplo**

  Por favor, consulta `embedding/embedding.py` para un ejemplo de LeNet.



### Modelo
* **Escribiendo tu propio modelo**

1. **Heredar `BaseModel`**

    `BaseModel` maneja:
    * Heredado de `torch.nn.Module`
    * `__str__`: Modifica la función nativa `print` para imprimir el número de parámetros entrenables.

2. **Implementación de métodos abstractos**

    Implementa el método de paso hacia adelante `forward()`

* **Ejemplo**

  Por favor, consulta `model/model.py` para un ejemplo de LeNet.

### Pérdida (Loss)
Las funciones de pérdida personalizadas pueden implementarse en 'model/loss.py'. Úsalas cambiando el nombre dado en "loss" en el archivo de configuración por el nombre correspondiente.

#### Métricas
Las funciones de métricas se encuentran en 'model/metric.py'.

Puedes monitorear múltiples métricas proporcionando una lista en el archivo de configuración, por ejemplo:
  ```json
  "metrics": ["my_metric", "my_metric2"],
  ```

### Registro adicional
Si tienes información adicional que registrar, en `_train_epoch()` de tu clase de entrenador, únelas con `log` como se muestra a continuación antes de devolver:

  ```python
  additional_log = {"gradient_norm": g, "sensitivity": s}
  log = {**log, **additional_log}
  return log
  ```
  
### Pruebas (Testing)
Puedes probar el modelo entrenado ejecutando `test.py` pasando la ruta al checkpoint entrenado mediante el argumento `--resume`.

```bash
  python test.py --resume path/to/checkpoint.pth
```

### Datos de validación
En caso de que los datos de validación no se proporcionen en el conjunto de datos, puedes usar el `split_validation()` de la clase `BaseDataLoader`. De lo contrario, necesitas especificar la ruta al conjunto de datos de validación y realizar la configuración necesaria en `trained.py`. 

Para dividir los datos de validación desde un cargador de datos, llama a `BaseDataLoader.split_validation()`, luego devolverá un cargador de datos para validación del tamaño especificado en tu archivo de configuración.
El `validation_split` puede ser una proporción del conjunto de validación respecto a los datos totales (0.0 <= float < 1.0), o el número de muestras (0 <= int < `n_total_samples`).

**Nota**: el método `split_validation()` modificará el cargador de datos original
**Nota**: `split_validation()` devolverá `None` si `"validation_split"` está establecido en `0`

### Checkpoints (Puntos de control)
Puedes especificar el nombre de la sesión de entrenamiento en los archivos de configuración:
  ```json
  "name": "Rick_And_Morty",
  ```

Los checkpoints se guardarán en `save_dir/name/timestamp/checkpoint_epoch_n`, con la marca de tiempo en formato mmdd_HHMMSS.

Una copia del archivo de configuración se guardará en la misma carpeta.

**Nota**: los checkpoints contienen:
  ```python
  {
    'arch': arch,
    'epoch': epoch,
    'state_dict': self.model.state_dict(),
    'optimizer': self.optimizer.state_dict(),
    'monitor_best': self.mnt_best,
    'config': self.config
  }
  ```

### Visualización con TensorboardX
Esta plantilla soporta la visualización con [TensorboardX](https://github.com/lanpa/tensorboardX).
* **Uso de TensorboardX**

1. **Instalación**

    Sigue la guía de instalación en [TensorboardX](https://github.com/lanpa/tensorboardX).

2. **Ejecutar entrenamiento** 

    Establece la opción `tensorboardX` en el archivo de configuración como verdadera (true).

3. **Abrir servidor de tensorboard** 

    Escribe `tensorboard --logdir saved/log/` en la raíz del proyecto, luego el servidor se abrirá en `http://localhost:6006`

Por defecto, se registrará el valor de pérdida y las métricas especificadas en el archivo de configuración, imágenes de entrada y el histograma de los parámetros del modelo.
Si necesitas más visualizaciones, usa `add_scalar('tag', data)`, etc. en el método `trainer._train_epoch`.
Los métodos `add_something()` en esta plantilla son básicamente envoltorios (wrappers) para los del módulo `tensorboardX.SummaryWriter`. 

**Nota**: No es necesario especificar los pasos actuales, ya que la clase `WriterTensorboardX` definida en `logger/visualization.py` rastreará los pasos actuales.

## Contribuciones
No dudes en contribuir con cualquier tipo de función o mejora, aquí el estilo de código sigue PEP8

El código debe pasar la verificación de [Flake8](http://flake8.pycqa.org/en/latest/) antes de hacer commit.

## Tareas pendientes (TODOs)
- [ ] Crear una arquitectura única en la que se llamen embedding y modelo
- [ ] Entrenamiento basado en iteraciones (en lugar de basado en epochs)
- [ ] Múltiples optimizadores
- [ ] Diseño de registro (logging) configurable, nomenclatura de checkpoints
- [ ] Soporte para registro (logger) con `visdom`

## Licencia
Este proyecto está licenciado bajo la Licencia MIT. Consulta LICENSE para más detalles

## Agradecimientos
Este proyecto está inspirado por el proyecto [Pytorch-Template](https://github.com/victoresque/pytorch-template) de [victorresque](https://github.com/victoresque)

**Algunos otros repositorios dignos de mención**

* [fastai](https://github.com/fastai/fastai)
* [AllenNLP](https://github.com/allenai/allennlp)
