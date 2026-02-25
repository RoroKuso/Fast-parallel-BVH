# Very simple script to convert meshees(vertices and faces) from .obj to json

import json

SCALE = 0.2

Y_OFFSET = 0.32

def read_file(path, out):
    dict_data = {'positions': [], 'indices': []}
    with open(path, 'r') as file:
        for line in file:
            data = line.split()
            # print(data)
            
            if data[0] == 'v':
                x, y, z = float(data[1])*SCALE, float(data[2])*SCALE + Y_OFFSET, float(data[3])*SCALE
                dict_data['positions'] += [x, y, z]
            else:
                x, y, z = int(data[1]), int(data[2]), int(data[3])
                dict_data['indices'] += [x-1, y-1, z-1]
        
    with open(out, 'w') as json_f:
        json.dump(dict_data, json_f)


if __name__ == "__main__":
    read_file('penguin.obj', 'penguin.json')

