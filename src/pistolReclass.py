######################
## Tommy Peer
## A-PRCS
## Changing Pistol Image Class to 4
######################

import os

def reclassPistols(labels_dir, old_class=0, new_class=4):
    reclassed = 0
    skipped = 0

    for filename in os.listdir(labels_dir):
        if not filename.endswith('#####'):
            continue

        filepath = os.path.join(labels_dir, filename)
        new_lines = []
        file_changed = False

        with open(filepath, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split()
            if not parts:
                new_lines.append(line)
                continue

            class_id = int(parts[0])  # extract class id from line

            if class_id == old_class:
                parts[0] = str(new_class)
                new_lines.append(' '.join(parts) + '\n')
                file_changed = True
            else:
                new_lines.append(line)

        if file_changed:
            with open(filepath, 'w') as f:
                f.writelines(new_lines)
            reclassed += 1
        else:
            skipped += 1

    print(f"Remapped: {reclassed} files")
    print(f"Skipped:  {skipped} files")

# set to desired path
if __name__ == '__main__':
    pistol_train = 'C:/cyberEng/integrationDoneRight/aprcs/datasets/fullSet/Pistols.v1-resize-416x416.yolo26/train/labels' # desired path


    print("Remapping train labels...")
    reclassPistols(pistol_train)

    print("Done - pistol class remapped from 0 to 4")
